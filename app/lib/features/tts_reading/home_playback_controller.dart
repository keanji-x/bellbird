import 'dart:async';
import 'dart:ui' show Locale;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show PlatformException;

import '../../core/l10n/app_strings.dart';
import '../../core/capabilities/model_capabilities.dart';
import '../../core/platform/models/language_registry_gen.dart';
import '../../core/platform/models/model_guide_info.dart';
import 'passage_timeline.dart';
import 'reading_language_policy.dart';
import '../../core/platform/models/reading_setup.dart';
import '../../core/platform/voice_models.dart';
import '../voice_studio/role_api.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/morandi_palettes.dart';

/// Outcome returned by [HomePlaybackController.selectVoice] so the view layer
/// can trigger haptics or error snackbars without coupling the controller to UI.
enum VoiceSelectOutcome { unchanged, blocked, failed, selected }

/// Pure [ChangeNotifier] owning home playback, native hydration, voice/role
/// selection, passage timeline, scrub state, and reading-setup lifecycle.
class HomePlaybackController extends ChangeNotifier {
  HomePlaybackController({
    required this.bridge,
    required this.roleApi,
    this._languageController,
    bool Function()? isAppPaused,
    String Function()? resolveSystemLanguageCode,
    this._resolveModelLabel,
    this._onUnavailableHaptic,
    this._onSelectionHaptic,
  }) : _isAppPaused = isAppPaused ?? (() => false),
       _resolveSystemLanguageCode =
           resolveSystemLanguageCode ?? (() => 'zh') {
    _timeline = PassageTimeline(SamplePassage.defaultForLanguage());
    _recomputeEstimatedSeconds();
    _subscribePlayback();
    _subscribeEngineInit();
    _startLoadingHintTimer();
    _voiceLoad = _hydrateFromNative();
  }

  final VoicePlatformBridge bridge;
  final RoleApi? roleApi;
  AppLanguageController? _languageController;
  final bool Function() _isAppPaused;
  final String Function() _resolveSystemLanguageCode;
  final String Function(EngineStatus status, Locale locale)? _resolveModelLabel;
  final void Function()? _onUnavailableHaptic;
  final void Function()? _onSelectionHaptic;

  bool _disposed = false;
  int _languageRevision = 0;
  String? _lastLanguageCode;
  String? _preferredReadingLanguage;
  RoleCatalog? _catalog;
  bool _initialCleanup = true;
  StreamSubscription<PreviewPlaybackEvent>? _playbackSub;
  StreamSubscription<EngineInitProgress>? _engineInitSub;

  List<VoiceItem> _voices = const [];
  final ValueNotifier<VoicePlayback> playback = ValueNotifier<VoicePlayback>((
    voice: VoiceItem.placeholder,
    phase: PreviewPhase.loading,
    amplitude: 0.0,
  ));

  int _requestId = 0;
  double _retryProgress = 0;
  bool _loading = true;
  bool _showWaitHint = false;
  Timer? _hintTimer;
  EngineInitProgress? _initProgress;
  StartupSnapshot? _startupSnapshot;
  (String, String?, ModelModality, String?)? _lastRecordedAppearance;
  bool _showLoadingHint = false;
  Timer? _loadingHintTimer;
  bool _modelSwitching = false;
  ModelModality? _switchTargetModality;
  String? _switchTargetLabel;
  int _switchEpoch = 0;
  VoiceItem? _pendingVoice;
  int _selectionRevision = 0;
  int _voiceActionEpoch = 0;
  late Future<void> _voiceLoad;
  final ReadingSetupState reading = ReadingSetupState();
  Timer? _confirmationTimer;
  Future<SettingsDestination>? _launch;
  bool _configuring = false;
  int _refreshRevision = 0;
  EngineStatus _engineStatus = const EngineStatus(ready: false);
  DeviceModelGuideInfo? _modelGuideInfo;
  bool _recheckingModel = false;
  bool _recheckPending = false;

  late PassageTimeline _timeline;
  double? _scrubProgress;
  double _progress = 0.0;
  int _totalSeconds = 12;

  MorandiPalette _fromPalette = MorandiPalette.defaultSurface;
  int _paletteEpoch = 0;

  // --- Public read-only state ---
  RoleCatalog? get catalog => _catalog;
  List<VoiceItem> get voices => _voices;
  VoiceItem get currentVoice => playback.value.voice;
  PreviewPhase get phase => playback.value.phase;
  double get amplitude => playback.value.amplitude;
  int get requestId => _requestId;
  bool get loading => _loading || _modelSwitching;
  bool get modelSwitching => _modelSwitching;
  bool get showWaitHint => _showWaitHint;
  EngineInitProgress? get initProgress => _initProgress;
  bool get _hasStartupMismatch =>
      (_initProgress?.modalityUnknown ?? false) ||
      (_initProgress?.modality != null &&
          _startupSnapshot?.lastModality != _initProgress!.modality);

  ModelModality? get startupModality {
    if (_modelSwitching) {
      return _initProgress?.modality ?? _switchTargetModality;
    }
    return _hasStartupMismatch
        ? _initProgress?.modality
        : (_initProgress?.modality ?? _startupSnapshot?.lastModality);
  }

  String? get startupModelLabel {
    final live = _initProgress?.modelName.trim() ?? '';
    if (live.isNotEmpty) return live;
    if (_modelSwitching) return _switchTargetLabel;
    return _hasStartupMismatch ? null : _startupSnapshot?.modelLabel;
  }

  MorandiPalette get startupPalette => _modelSwitching
      ? MorandiPalette.defaultSurface
      : ((_hasStartupMismatch
                ? null
                : MorandiPalette.byKey(_startupSnapshot?.paletteKey)) ??
            MorandiPalette.defaultSurface);
  bool get showLoadingHint => _showLoadingHint || _modelSwitching;
  bool get configuring => _configuring;
  Future<void> get voiceLoad => _voiceLoad;
  EngineStatus get engineStatus => _engineStatus;
  ModelCapabilities get capabilities => ModelCapabilities.resolve(
    status: _engineStatus,
    voiceCount: _voices.length,
    roleCatalogAvailable: _catalog != null,
  );
  ReadingLanguageResolution get readingLanguage => resolveReadingLanguage(
    supportedLanguages: capabilities.supportedLanguages,
    uiLanguageCode: _languageCode(),
    preferredLanguageCode: _preferredReadingLanguage,
  );
  DeviceModelGuideInfo? get modelGuideInfo => _modelGuideInfo;
  bool get recheckingModel => _recheckingModel;
  PassageTimeline get timeline => _timeline;
  SamplePassage get passage => _timeline.passage;
  double? get scrubProgress => _scrubProgress;
  double get progress => _progress;
  int get totalSeconds => _totalSeconds;
  MorandiPalette get fromPalette => _fromPalette;
  int get paletteEpoch => _paletteEpoch;

  bool get voicesUnavailable =>
      !loading &&
      _engineStatus.ready &&
      ModelModality.fromRaw(_engineStatus.modality) != ModelModality.music &&
      _voices.isEmpty;
  bool get missingModel => !loading && !_engineStatus.ready;
  String get modelDownloadUrl =>
      _modelGuideInfo?.downloadUrl ?? DeviceModelGuideInfo.defaultDownloadUrl;

  void attachLanguageController(AppLanguageController controller) {
    _languageController = controller;
  }

  String _languageCode() {
    final pref = _languageController?.preference ?? AppLanguage.system;
    return switch (pref) {
      AppLanguage.en => 'en',
      AppLanguage.es => 'es',
      AppLanguage.zh => 'zh',
      AppLanguage.th => 'th',
      AppLanguage.system => _resolveSystemLanguageCode(),
    };
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  void _invalidatePendingVoiceSelection() {
    ++_selectionRevision;
    ++_voiceActionEpoch;
    _pendingVoice = null;
  }

  /// Keeps the default sample passage aligned with the effective app locale
  /// and active model's supported reading languages.
  void syncDefaultPassageForLocale(
    String languageCode, {
    bool stopIfChanged = false,
    bool notify = true,
  }) {
    final previous = _lastLanguageCode;
    _lastLanguageCode = languageCode;
    if (previous == null || previous == languageCode) return;
    if (_passageIsCustom) return;
    final expected = _defaultPassageFor(currentVoice, languageCode);
    if (expected.id != passage.id) {
      _timeline = PassageTimeline(expected);
      _progress = 0.0;
      _retryProgress = 0.0;
      _scrubProgress = null;
      _recomputeEstimatedSeconds();
      if (stopIfChanged) {
        ++_requestId;
        _invalidatePendingVoiceSelection();
        if (phase.active) {
          unawaited(stopPreview());
          return;
        }
      }
      if (!phase.active && phase == PreviewPhase.failed) {
        _setPreview(PreviewPhase.ready);
      }
      if (notify) {
        _notify();
      }
    }
  }

  /// Explicitly selects the active TTS reading language for the session,
  /// switches the audition passage to that language, invalidates all pending
  /// requests (including delayed `selectVoice` callbacks), and cleanly stops
  /// any in-flight preview.
  Future<void> selectReadingLanguage(String code) async {
    final norm =
        LanguageRegistryGen.canonicalCode(code) ??
        LanguageRegistryGen.primarySubtag(code) ??
        code.trim().toLowerCase();
    if (norm.isEmpty) return;
    final supported = capabilities.supportedLanguages;
    if (supported.isNotEmpty && !capabilities.supportsLanguage(norm)) {
      return;
    }
    ++_requestId;
    _invalidatePendingVoiceSelection();
    _preferredReadingLanguage = norm;
    _timeline = PassageTimeline(SamplePassage.forReadingLanguage(norm));
    _progress = 0.0;
    _retryProgress = 0.0;
    _scrubProgress = null;
    _recomputeEstimatedSeconds();
    if (phase.active) {
      await stopPreview();
    } else {
      if (phase == PreviewPhase.failed) {
        _setPreview(PreviewPhase.ready);
      }
      _notify();
    }
  }

  bool get _passageIsCustom => passage.isCustom;

  SamplePassage _defaultPassageFor(
    VoiceItem voice,
    String languageCode, {
    List<String>? supportedLanguages,
  }) {
    final supported = supportedLanguages ?? capabilities.supportedLanguages;
    if (supported.isNotEmpty) {
      final res = resolveReadingLanguage(
        supportedLanguages: supported,
        uiLanguageCode: languageCode,
        preferredLanguageCode: _preferredReadingLanguage,
      );
      return SamplePassage.forReadingLanguage(res.activeCode);
    }
    final voiceLang = voice.style == null && !voice.isPlaceholder
        ? voice.languageTag
        : null;
    return SamplePassage.defaultForLanguage(
      languageCode: languageCode,
      voiceLanguageTag: voiceLang,
    );
  }

  /// Single persistence entry point for both TTS and Music appearance hints.
  void recordUiAppearance({
    required String paletteKey,
    String? title,
    required ModelModality modality,
    String? modelLabel,
  }) {
    final trimmedTitle = title?.trim();
    final trimmedLabel = modelLabel?.trim();
    final next = (
      paletteKey,
      (trimmedTitle == null || trimmedTitle.isEmpty) ? null : trimmedTitle,
      modality,
      (trimmedLabel == null || trimmedLabel.isEmpty) ? null : trimmedLabel,
    );
    if (_lastRecordedAppearance == next) return;
    _lastRecordedAppearance = next;
    unawaited(
      bridge.saveUiAppearance(
        paletteKey: next.$1,
        title: next.$2,
        modality: next.$3.name,
        modelLabel: next.$4,
      ),
    );
  }

  void _saveUiAppearance(VoiceItem voice, {EngineStatus? status}) {
    if (voice.isPlaceholder) return;
    final effectiveStatus = status ?? _engineStatus;
    if (!effectiveStatus.ready ||
        ModelModality.fromRaw(effectiveStatus.modality) == ModelModality.music) {
      return;
    }
    final locale = Locale(_languageCode());
    recordUiAppearance(
      paletteKey: voice.palette.key,
      title: AppStrings.forLocale(locale).voiceTitle(voice),
      modality: ModelModality.tts,
      modelLabel: _resolveModelLabel?.call(effectiveStatus, locale),
    );
  }

  Future<void> selectAppLanguage(AppLanguage next) async {
    _languageRevision++;
    _languageController?.setPreference(next);
    await bridge.setAppLanguage(next.storageKey);
    if (!_disposed) _saveUiAppearance(currentVoice);
  }

  /// Re-reads the platform's per-app language preference (e.g. after returning
  /// from Android 13+ System Settings -> App Languages) without letting stale
  /// async responses overwrite a newer in-app selection.
  Future<void> refreshAppLanguage() async {
    final langRevision = _languageRevision;
    final raw = await bridge.getAppLanguage();
    if (_disposed || langRevision != _languageRevision) return;
    _languageController?.setPreference(AppLanguage.fromStorageKey(raw));
  }

  void _setPreview(
    PreviewPhase nextPhase, {
    double amplitude = 0,
    VoiceItem? voice,
  }) {
    if (!nextPhase.waiting) {
      _hintTimer?.cancel();
      _showWaitHint = false;
    } else if (!phase.waiting) {
      _hintTimer = Timer(const Duration(milliseconds: 500), () {
        if (!_disposed && phase.waiting) {
          _showWaitHint = true;
          _notify();
        }
      });
    }
    playback.value = (
      voice: voice ?? currentVoice,
      phase: nextPhase,
      amplitude: amplitude,
    );
  }

  void _startLoadingHintTimer() {
    _loadingHintTimer?.cancel();
    _showLoadingHint = false;
    _loadingHintTimer = Timer(const Duration(milliseconds: 280), () {
      if (!_disposed && _loading) {
        _showLoadingHint = true;
        _notify();
      }
    });
  }

  void _stopLoadingHintTimer() {
    _loadingHintTimer?.cancel();
    _loadingHintTimer = null;
    _showLoadingHint = false;
  }

  /// Enters immediate calibration mode for an explicit user-initiated model
  /// switch, keeping internal [_loading] separate so native hydration still runs.
  int beginModelSwitch({
    ModelModality? targetModality,
    String? targetModelLabel,
  }) {
    final epoch = ++_switchEpoch;
    final trimmed = targetModelLabel?.trim() ?? '';
    _modelSwitching = true;
    _switchTargetModality = targetModality;
    _switchTargetLabel = trimmed.isEmpty ? null : trimmed;
    _initProgress = null;
    _fromPalette = MorandiPalette.defaultSurface;
    _paletteEpoch++;
    ++_requestId;
    _invalidatePendingVoiceSelection();
    if (phase.active) {
      unawaited(stopPreview());
    } else {
      _notify();
    }
    return epoch;
  }

  /// Exits model-switch calibration mode when [epoch] matches the active switch.
  void endModelSwitch(int epoch) {
    if (epoch != _switchEpoch || !_modelSwitching) return;
    _modelSwitching = false;
    _switchTargetModality = null;
    _switchTargetLabel = null;
    _notify();
  }

  void _subscribeEngineInit() {
    _engineInitSub = bridge.engineInitEvents.listen(
      (progress) {
        if (_disposed || progress.stage == EngineInitStage.traceUpdated) return;
        _initProgress = progress;
        if (loading) {
          if (!_modelSwitching && _hasStartupMismatch) {
            _fromPalette = MorandiPalette.defaultSurface;
            _paletteEpoch++;
          }
          _notify();
        }
      },
      onError: (_) {},
    );
  }

  void _subscribePlayback() {
    _playbackSub = bridge.playbackEvents.listen(
      (event) {
        if (_disposed || event.requestId != _requestId || !phase.active) return;
        _engineStatus = _engineStatus.withAcceleration(event.htpActive);
        if (event.failed) {
          _setPreview(PreviewPhase.failed);
          _notify();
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
        _notify();
      },
      onError: (_) {
        if (!_disposed && phase.active) {
          _setPreview(PreviewPhase.failed);
          _notify();
        }
      },
    );
  }

  Future<void> _hydrateFromNative({bool isHotReload = false}) async {
    final revision = _refreshRevision;
    final langRevision = _languageRevision;

    var loadVoicesFailed = false;
    try {
      // Stage 1: restore language and last-known neutral appearance without
      // waiting on native EngineBridge initialization. During a hot-reload,
      // skip applying the prior model's cached snapshot hints so a cross-modality
      // switch never flashes the old modality's title or palette.
      final startup = await bridge.getStartupSnapshot();
      if (_disposed) return;
      if (langRevision == _languageRevision) {
        _languageController?.setPreference(
          AppLanguage.fromStorageKey(startup.appLanguage),
        );
      }
      if (!isHotReload) {
        _startupSnapshot = startup;
        if (_loading) {
          _fromPalette = startupPalette;
          _paletteEpoch++;
          _notify();
        }
      }

      // Stage 2 (authoritative): wait once on engine init, then load the catalog
      // strictly according to reported engine capabilities.
      final status = await bridge.getEngineStatus();
      if (_disposed) return;

      if (!status.ready) {
        // In CRASH_LOOP recovery mode, present the recovery banner immediately without waiting
        // on multi-GB `.bbpack` SHA-256 verification inside `getDeviceModelGuideInfo()`.
        final modelGuide = status.isCrashLoopDeferred
            ? (_modelGuideInfo ?? DeviceModelGuideInfo.fallback())
            : await bridge.getDeviceModelGuideInfo();
        if (_disposed) return;
        final languageCode = _languageCode();
        final needsCanvasReset =
            _engineStatus.ready ||
            _fromPalette != MorandiPalette.defaultSurface ||
            playback.value.voice != VoiceItem.placeholder ||
            _voices.isNotEmpty ||
            _catalog != null;
        if (revision == _refreshRevision) {
          _engineStatus = status;
          _modelGuideInfo = modelGuide;
          reading.refresh(startup.readingSetup, modelReady: false);
        }
        _catalog = null;
        _voices = const [];
        _lastRecordedAppearance = null;
        _invalidatePendingVoiceSelection();
        _stopLoadingHintTimer();
        _loading = false;
        _fromPalette = MorandiPalette.defaultSurface;
        if (needsCanvasReset) {
          _paletteEpoch++;
        }
        if (playback.value.voice != VoiceItem.placeholder ||
            playback.value.phase != PreviewPhase.ready ||
            playback.value.amplitude != 0.0) {
          playback.value = (
            voice: VoiceItem.placeholder,
            phase: PreviewPhase.ready,
            amplitude: 0.0,
          );
        }
        if (!passage.isCustom) {
          _timeline = PassageTimeline(
            _defaultPassageFor(VoiceItem.placeholder, languageCode),
          );
        }
        _recomputeEstimatedSeconds();
        _notify();
        return;
      }

      loadVoicesFailed = true;
      final (catalog, voices, activeId) = await _loadVoices(status);
      loadVoicesFailed = false;
      if (_disposed) return;
      final matchedIdx = voices.indexWhere((v) => v.voiceId == activeId);
      final activeVoice = voices.isEmpty
          ? VoiceItem.placeholder
          : voices[matchedIdx >= 0 ? matchedIdx : 0];
      final languageCode = _languageCode();
      _saveUiAppearance(activeVoice, status: status);

      final prevEngineStatus = _engineStatus;
      if (revision == _refreshRevision) {
        _engineStatus = status;
        _modelGuideInfo = null;
        reading.refresh(startup.readingSetup, modelReady: true);
      }
      if (status.engineGeneration != prevEngineStatus.engineGeneration ||
          !listEquals(
            status.supportedLanguages,
            prevEngineStatus.supportedLanguages,
          )) {
        _invalidatePendingVoiceSelection();
      }
      _catalog = catalog;
      _voices = voices;
      _stopLoadingHintTimer();
      _loading = false;
      _fromPalette = activeVoice.palette;
      playback.value = (
        voice: activeVoice,
        phase: phase == PreviewPhase.queued
            ? PreviewPhase.queued
            : PreviewPhase.ready,
        amplitude: 0.0,
      );
      final nextSupported =
          ModelModality.fromRaw(status.modality) == ModelModality.music
          ? const <String>[]
          : status.supportedLanguages;
      if (nextSupported.isNotEmpty && _preferredReadingLanguage != null) {
        final pref =
            LanguageRegistryGen.canonicalCode(_preferredReadingLanguage) ??
            LanguageRegistryGen.primarySubtag(_preferredReadingLanguage);
        if (pref == null || !nextSupported.contains(pref)) {
          _preferredReadingLanguage = null;
        }
      }
      if (!passage.isCustom) {
        final nextPassage = _defaultPassageFor(
          activeVoice,
          languageCode,
          supportedLanguages: nextSupported,
        );
        if (nextPassage.id != passage.id) {
          _progress = 0.0;
          _retryProgress = 0.0;
          _scrubProgress = null;
        }
        _timeline = PassageTimeline(nextPassage);
      }
      _recomputeEstimatedSeconds();
      _notify();
    } on Object {
      if (!_disposed && loadVoicesFailed) {
        _catalog = null;
        _voices = const [];
        _invalidatePendingVoiceSelection();
      }
    } finally {
      if (!_disposed && _loading) {
        _stopLoadingHintTimer();
        _loading = false;
        if (playback.value.phase == PreviewPhase.loading) {
          playback.value = (
            voice: playback.value.voice,
            phase: PreviewPhase.ready,
            amplitude: 0.0,
          );
        }
        _notify();
      }
    }
  }

  Future<(RoleCatalog?, List<VoiceItem>, String)> _loadVoices(
    EngineStatus status,
  ) async {
    if (status.supportsStyleControl && roleApi != null) {
      final loaded = await _readRoles();
      if (loaded != null && loaded.voices.isNotEmpty) {
        return (loaded, loaded.voices, loaded.activeId);
      }
    }
    final (loadedVoices, defaultId) = await (
      bridge.listVoices(),
      bridge.getDefaultVoiceId(),
    ).wait;
    return (null, loadedVoices, defaultId);
  }

  Future<RoleCatalog?> _readRoles() async {
    try {
      final loaded = await roleApi?.load();
      if (_initialCleanup && loaded != null && !_disposed) {
        _initialCleanup = false;
        await roleApi!.cleanup();
      }
      return loaded;
    } on PlatformException {
      return null;
    }
  }

  Future<void> reloadVoices() async {
    if (_loading) return;
    ++_refreshRevision;
    _invalidatePendingVoiceSelection();
    _loading = true;
    if (!_modelSwitching) {
      _initProgress = null;
    }
    _startupSnapshot = null;
    _lastRecordedAppearance = null;
    _fromPalette = MorandiPalette.defaultSurface;
    _paletteEpoch++;
    _catalog = null;
    _voices = const [];
    playback.value = (
      voice: VoiceItem.placeholder,
      phase: PreviewPhase.loading,
      amplitude: 0.0,
    );
    _startLoadingHintTimer();
    _notify();
    _voiceLoad = _hydrateFromNative(isHotReload: true);
    await _voiceLoad;
  }

  Future<void> refreshSystemTtsStatus() async {
    // Avoid a resume racing first-load state and overwriting a queued request.
    if (_loading) {
      await _voiceLoad;
      if (_disposed) return;
    }
    final revision = ++_refreshRevision;
    // A rapid return can race the method-channel response.
    await _launch;
    if (_disposed || revision != _refreshRevision) return;
    final (setup, status) = await (
      bridge.readingSetup(),
      bridge.getEngineStatus(),
    ).wait;
    if (_disposed || revision != _refreshRevision) return;
    final skipGuide = status.ready || status.isCrashLoopDeferred;
    final guide = skipGuide ? null : await bridge.getDeviceModelGuideInfo();
    if (_disposed || revision != _refreshRevision) return;
    final prevStatus = _engineStatus;
    _engineStatus = status;
    _modelGuideInfo = skipGuide ? null : guide;
    reading.refresh(setup, modelReady: status.ready);
    final hasModelIdentity =
        status.modelName.isNotEmpty || status.modelSourceKey.isNotEmpty;
    final generationChanged = status.engineGeneration > 0 &&
        prevStatus.engineGeneration != status.engineGeneration;
    final modelChanged = prevStatus.ready &&
        status.ready &&
        (generationChanged ||
            (hasModelIdentity &&
                (prevStatus.modelName != status.modelName ||
                    prevStatus.modelSourceKey != status.modelSourceKey)));
    if (!status.ready) {
      // Preserve the active onboarding subtree (e.g. an in-flight download UI)
      // when already settled in the neutral missing-model state.
      final needsCanvasReset = prevStatus.ready ||
          _fromPalette != MorandiPalette.defaultSurface ||
          playback.value.voice != VoiceItem.placeholder ||
          _voices.isNotEmpty ||
          _catalog != null;
      _catalog = null;
      _voices = const [];
      _lastRecordedAppearance = null;
      _voiceActionEpoch++;
      _selectionRevision++;
      _pendingVoice = null;
      _fromPalette = MorandiPalette.defaultSurface;
      if (needsCanvasReset) {
        _paletteEpoch++;
      }
      if (playback.value.voice != VoiceItem.placeholder ||
          playback.value.phase != PreviewPhase.ready ||
          playback.value.amplitude != 0.0) {
        playback.value = (
          voice: VoiceItem.placeholder,
          phase: PreviewPhase.ready,
          amplitude: 0.0,
        );
      }
    }
    _notify();
    _confirmationTimer?.cancel();
    if (reading.prompt == ReadingPrompt.confirmed) {
      _confirmationTimer = Timer(const Duration(seconds: 3), () {
        if (!_disposed) {
          reading.dismissConfirmation();
          _notify();
        }
      });
    }
    final needsTtsVoiceHydrate =
        !_loading &&
        status.ready &&
        ModelModality.fromRaw(status.modality) != ModelModality.music &&
        _voices.isEmpty;
    if (needsTtsVoiceHydrate || modelChanged) await reloadVoices();
  }

  /// Apply an authoritative [EngineStatus] returned from native without triggering another open.
  void applyEngineStatus(EngineStatus status) {
    if (_disposed) return;
    _engineStatus = status;
    _loading = false;
    _stopLoadingHintTimer();
    _notify();
  }

  /// Rechecks model availability. Returns `true` when engine is ready after check.
  /// Coalesces concurrent callers so an in-flight activation callback is never dropped.
  Future<bool> recheckModelPack() async {
    if (_recheckingModel) {
      _recheckPending = true;
      return _engineStatus.ready;
    }
    _recheckingModel = true;
    _notify();
    try {
      do {
        _recheckPending = false;
        await refreshSystemTtsStatus();
      } while (_recheckPending && !_disposed);
      return _engineStatus.ready;
    } finally {
      _recheckPending = false;
      if (!_disposed) {
        _recheckingModel = false;
        _notify();
      }
    }
  }

  bool beginConfiguring() {
    if (_configuring) return false;
    _configuring = true;
    return true;
  }

  void endConfiguring() {
    _launch = null;
    _configuring = false;
  }

  void invalidatePendingRequests() {
    ++_requestId;
    _notify();
  }

  Future<SettingsDestination> launchSettings(bool general) {
    final future = _launchSettingsInternal(general);
    _launch = future;
    return future;
  }

  Future<SettingsDestination> _launchSettingsInternal(bool general) async {
    final route = await bridge.openTtsSettings(general: general);
    if (route == SettingsDestination.tts ||
        route == SettingsDestination.general) {
      reading.openedSettings();
    }
    return route;
  }

  void _recomputeEstimatedSeconds() {
    final chars = _timeline.text.replaceAll(RegExp(r'\s+'), '').length;
    final secs = (chars.clamp(1, 5000) * 0.18).round();
    _totalSeconds = secs.clamp(2, 120);
  }

  Future<VoiceSelectOutcome> switchVoiceByDelta(int delta) async {
    // Resolve relative to the persisted selection, never to the fallback list.
    await _voiceLoad;
    if (_disposed || _voices.length <= 1) return VoiceSelectOutcome.unchanged;
    final index = _voices.indexOf(_pendingVoice ?? currentVoice);
    return selectVoice(_voices[(index + delta) % _voices.length]);
  }

  Future<VoiceSelectOutcome> selectVoice(
    VoiceItem voice, {
    bool fromSheet = false,
  }) async {
    if (_pendingVoice == null && voice == currentVoice) {
      if (fromSheet) await togglePlayPause();
      return VoiceSelectOutcome.unchanged;
    }
    if (!_engineStatus.ready) return VoiceSelectOutcome.blocked;
    // MethodChannel writes are ordered. Only the latest tap should start audio.
    final requestAtSelection = _requestId;
    final revision = ++_selectionRevision;
    final voiceEpoch = _voiceActionEpoch;
    _pendingVoice = voice;
    try {
      if (voice.style != null) {
        await roleApi!.select(voice.voiceId);
      } else {
        await bridge.setDefaultVoiceId(voice.voiceId);
      }
    } on PlatformException {
      return revision == _selectionRevision &&
              voiceEpoch == _voiceActionEpoch &&
              _engineStatus.ready &&
              !_disposed
          ? VoiceSelectOutcome.failed
          : VoiceSelectOutcome.blocked;
    } finally {
      if (revision == _selectionRevision) _pendingVoice = null;
    }
    if (_disposed ||
        revision != _selectionRevision ||
        voiceEpoch != _voiceActionEpoch ||
        !_engineStatus.ready) {
      return VoiceSelectOutcome.blocked;
    }

    _onSelectionHaptic?.call();
    final keep =
        passage.isCustom || voice.languageTag == currentVoice.languageTag;
    final play =
        (phase.active || (fromSheet && requestAtSelection == _requestId)) &&
        !_isAppPaused();
    // Before audio starts, the visual focus may be a placeholder line.
    final resume = switch (phase) {
      _ when !play || !keep => 0.0,
      PreviewPhase.queued || PreviewPhase.generating => _retryProgress,
      _ => _timeline.startOf(activeLineIndex()),
    };
    final languageCode = _languageCode();
    _saveUiAppearance(voice);
    _fromPalette = currentVoice.palette;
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
    _notify();
    if (play) await startPreview(startProgress: resume);
    return VoiceSelectOutcome.selected;
  }

  Future<void> togglePlayPause() async {
    if (phase.active) {
      await stopPreview();
    } else {
      final start = phase == PreviewPhase.failed
          ? _retryProgress
          : (_progress >= 0.96 ? 0.0 : _progress);
      await startPreview(startProgress: start);
    }
  }

  Future<void> startPreview({required double startProgress}) async {
    if (_configuring || _disposed) return;
    final id = ++_requestId;
    _retryProgress = startProgress.clamp(0.0, 0.92);
    if (_loading) {
      _setPreview(PreviewPhase.queued);
      _notify();
      await _voiceLoad;
      if (_disposed || id != _requestId) return;
    }
    final voice = currentVoice;
    if (!_engineStatus.ready || voice.isPlaceholder) {
      _setPreview(PreviewPhase.ready);
      _notify();
      _onUnavailableHaptic?.call();
      return;
    }
    if (!passage.isCustom &&
        capabilities.hasSupportedLanguages &&
        !capabilities.supportsLanguage(passage.languageCode)) {
      _timeline = PassageTimeline(
        SamplePassage.forReadingLanguage(readingLanguage.activeCode),
      );
      _progress = 0.0;
      _retryProgress = 0.0;
      _scrubProgress = null;
      _recomputeEstimatedSeconds();
    }
    if (_timeline.text.trim().isEmpty) {
      _progress = 0.0;
      _retryProgress = 0.0;
      _setPreview(PreviewPhase.ready);
      _notify();
      return;
    }
    _progress = _retryProgress;
    _setPreview(PreviewPhase.generating);
    _notify();
    try {
      final resolvedSpeaker = voice.speakerId.isNotEmpty
          ? voice.speakerId
          : (_catalog?.baseSpeakerId ?? '');
      // Saved designed anchors have their design prompt baked into the audio
      // anchor, so send '' instead of re-applying it at synthesis time. Plain
      // engine voices (style == null) must keep controlPrompt == null.
      final isSavedDesigned =
          voice.roleBacking is DesignedAnchorBacking &&
          resolvedSpeaker.startsWith('custom_');
      await bridge.startPreview(
        requestId: id,
        voiceId: resolvedSpeaker,
        controlPrompt: isSavedDesigned ? '' : voice.style?.prompt,
        voiceDesign: false,
        text: _timeline.text,
        speechRate: 1.0,
        startProgress: _progress,
      );
    } on Exception {
      if (!_disposed && id == _requestId) {
        _setPreview(PreviewPhase.failed);
        _notify();
      }
    }
  }

  Future<void> stopPreview() async {
    ++_requestId;
    final queued = phase == PreviewPhase.queued;
    _setPreview(_loading ? PreviewPhase.loading : PreviewPhase.ready);
    _notify();
    if (!queued) await bridge.stopPreview();
  }

  Future<void> jumpToLine(int lineIndex) =>
      startPreview(startProgress: _timeline.startOf(lineIndex));

  void selectPassage(SamplePassage nextPassage) {
    _invalidatePendingVoiceSelection();
    if (!nextPassage.isCustom &&
        capabilities.hasSupportedLanguages &&
        !capabilities.supportsLanguage(nextPassage.languageCode)) {
      ++_requestId;
      _timeline = PassageTimeline(
        SamplePassage.forReadingLanguage(readingLanguage.activeCode),
      );
      _progress = 0.0;
      _retryProgress = 0.0;
      _scrubProgress = null;
      _recomputeEstimatedSeconds();
      if (phase.active) {
        unawaited(stopPreview());
      } else {
        _notify();
      }
      return;
    }
    if (!nextPassage.isCustom &&
        capabilities.hasSupportedLanguages &&
        capabilities.supportsLanguage(nextPassage.languageCode)) {
      _preferredReadingLanguage =
          LanguageRegistryGen.canonicalCode(nextPassage.languageCode) ??
          LanguageRegistryGen.primarySubtag(nextPassage.languageCode);
    }
    _timeline = PassageTimeline(nextPassage);
    _progress = 0.0;
    _retryProgress = 0.0;
    _scrubProgress = null;
    _recomputeEstimatedSeconds();
    _notify();
    if (nextPassage.hasContent) {
      unawaited(startPreview(startProgress: 0.0));
    }
  }

  void applyCatalogAfterRoleChange(RoleCatalog next) {
    if (_disposed || !_engineStatus.ready) return;
    _fromPalette = currentVoice.palette;
    _catalog = next;
    _voices = next.voices;
    final selected = _voices.firstWhere(
      (v) => v.voiceId == next.activeId,
      orElse: () => _voices.first,
    );
    _saveUiAppearance(selected);
    _setPreview(PreviewPhase.ready, voice: selected);
    _notify();
  }

  int activeLineIndex() {
    if (_scrubProgress case final position?) {
      return _timeline.lineAtSlider(position);
    }
    // Show context above the focus line before the first playback.
    if (phase != PreviewPhase.playing &&
        _progress == 0 &&
        _timeline.lastLine >= 2) {
      return 2;
    }
    return _timeline.lineAt(_progress);
  }

  void updateScrub(double position) {
    _scrubProgress = position;
    _notify();
  }

  void cancelScrub() {
    _scrubProgress = null;
    _notify();
  }

  void finishScrub(double position) {
    _scrubProgress = null;
    _notify();
    unawaited(startPreview(startProgress: _timeline.seekAtSlider(position)));
  }

  @override
  void dispose() {
    _disposed = true;
    _confirmationTimer?.cancel();
    _hintTimer?.cancel();
    _loadingHintTimer?.cancel();
    _engineInitSub?.cancel();
    _playbackSub?.cancel();
    playback.dispose();
    unawaited(bridge.stopPreview());
    super.dispose();
  }
}
