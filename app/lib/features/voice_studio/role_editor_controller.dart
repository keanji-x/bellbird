import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import 'role_api.dart';
import '../../core/platform/tts_platform_channel.dart';
import 'inline_voice_recorder.dart';

enum RoleEditorError {
  trimPlay,
  importNoSpeech,
  importReadFailed,
  importAnchorFailed,
  saveFailed,
}

/// Pure [ChangeNotifier] owning the [RoleEditor] draft state machine backed by
/// [RoleBacking], preview playback events, raw clip playback, validation, and
/// `design()` / `save()` orchestration.
class RoleEditorController extends ChangeNotifier {
  RoleEditorController({
    required this.api,
    required this.bridge,
    required this.catalog,
    required this._sentence,
    this.initial,
    this.copy = false,
    String Function()? resolveRoleName,
    String Function()? resolveClipName,
  }) : _promptText = initial?.style?.prompt ?? '',
       _dirty = copy,
       _draftBacking = initial?.style == null
           ? const BuiltinDefaultBacking()
           : initial!.style!.backing {
    _recorder = InlineVoiceRecordingController(
      api: api,
      resolveRoleName: resolveRoleName ?? (() => resolvedTitleFallback()),
      resolveClipName: resolveClipName ?? (() => 'Recording'),
      onEnrolled: applyRecordedVoice,
    )..addListener(_onRecorderChanged);
    _events = bridge.playbackEvents.listen(
      (event) {
        if (_disposed || event.requestId != _request) return;
        _phase = event.failed
            ? PreviewPhase.failed
            : event.playing && !event.completed
            ? PreviewPhase.playing
            : PreviewPhase.ready;
        _amplitude = event.amplitude;
        if (!_phase.active) _request = null;
        _notify();
      },
      onError: (_) {
        if (!_disposed && _request != null) {
          _request = null;
          _phase = PreviewPhase.failed;
          _notify();
        }
      },
    );
  }

  // Editor previews use negative IDs so they never collide with home playback.
  static int _nextId = 0;

  final RoleApi api;
  final VoicePlatformBridge bridge;
  final RoleCatalog catalog;
  final VoiceItem? initial;
  final bool copy;

  StreamSubscription<PreviewPlaybackEvent>? _events;
  late final InlineVoiceRecordingController _recorder;
  bool _disposed = false;

  int? _request;
  String _nameText = '';
  String _promptText;
  String _sentence;
  RoleBacking _draftBacking;
  bool _dirty;
  VoiceRegion? _region;
  PreviewPhase _phase = PreviewPhase.ready;
  double _amplitude = 0;
  bool _saving = false;
  bool _picking = false;
  bool _playingRaw = false;
  int _rawPlayToken = 0;
  RoleEditorError? _error;

  // --- Public read-only state ---
  InlineVoiceRecordingController get recorder => _recorder;
  String get nameText => _nameText;
  String get promptText => _promptText;
  String get sentence => _sentence;
  RoleBacking get draftBacking => _draftBacking;
  String get source => _draftBacking.anchoredVoiceId ?? '';
  String get description => sanitizeRolePrompt(_promptText);
  bool get dirty => _dirty;
  VoiceRegion? get region => _region;
  PreviewPhase get phase => _phase;
  double get amplitude => _amplitude;
  bool get saving => _saving;
  bool get picking => _picking;
  bool get playingRaw => _playingRaw;
  RoleEditorError? get error => _error;

  bool get editing => initial != null && !copy;
  bool get busyMedia => _picking || _recorder.active;
  bool get hasReferenceMedia => _draftBacking.isClonedAnchor;
  bool get hasMatchingDesignedAnchor =>
      _draftBacking.matchesBakedPrompt(description);
  bool get canPreview =>
      !_saving &&
      !busyMedia &&
      _promptText.runes.length <= RoleLimits.maxPromptChars &&
      (_promptText.trim().isEmpty || description.isNotEmpty);

  String? errorMessage(AppStrings s) => switch (_error) {
    null => null,
    RoleEditorError.trimPlay => s.trimPlayError,
    RoleEditorError.importNoSpeech => s.importNoSpeechError,
    RoleEditorError.importReadFailed => s.importReadFailedError,
    RoleEditorError.importAnchorFailed => s.importAnchorFailedError,
    RoleEditorError.saveFailed => s.saveRoleFailedError,
  };

  String resolvedTitle(AppStrings s) => _nameText.trim().isEmpty
      ? catalog.nextName(format: s.newRoleName)
      : _nameText.trim();

  String resolvedTitleFallback() =>
      _nameText.trim().isEmpty ? catalog.nextName() : _nameText.trim();

  void initializeName(String value) {
    _nameText = value;
  }

  void _onRecorderChanged() => _notify();

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  void markChanged({String? name, String? prompt}) {
    if (name != null) _nameText = name;
    if (prompt != null) _promptText = prompt;
    unawaited(stopPreview());
    stopRaw();
    _recorder.clearError();
    _dirty = true;
    _error = null;
    _notify();
  }

  void setSentence(String next) {
    _sentence = next;
    _notify();
  }

  void setPicking(bool value) {
    _picking = value;
    if (value) {
      _recorder.clearError();
      _error = null;
    }
    _notify();
  }

  void setError(RoleEditorError? next) {
    _error = next;
    _notify();
  }

  void applyRecordedVoice(String voiceSource, VoiceRegion newRegion) {
    if (_disposed) {
      unawaited(api.release(newRegion.clip));
      return;
    }
    final old = _region;
    _region = newRegion;
    _draftBacking = RoleBacking.fromRaw(
      source: voiceSource,
      designed: false,
      prompt: _promptText,
    );
    _dirty = true;
    _error = null;
    _notify();
    if (old != null && old.clip != newRegion.clip) {
      unawaited(api.release(old.clip));
    }
  }

  Future<void> applyTrimmedVoice(
    VoiceRegion newRegion,
    String voiceSource, {
    bool releasePrevious = false,
  }) async {
    final old = _region;
    _region = newRegion;
    _draftBacking = RoleBacking.fromRaw(
      source: voiceSource,
      designed: false,
      prompt: _promptText,
    );
    _dirty = true;
    _notify();
    if (releasePrevious && old != null && old.clip != newRegion.clip) {
      await api.release(old.clip);
    }
  }

  Future<bool> applyImportedAnchor(
    String voiceId, {
    String displayName = '',
  }) async {
    final old = _region;
    _region = null;
    _draftBacking = RoleBacking.fromRaw(
      source: voiceId,
      designed: false,
      prompt: _promptText,
    );
    var filledName = false;
    if (_nameText.trim().isEmpty && displayName.isNotEmpty) {
      _nameText = displayName;
      filledName = true;
    }
    _dirty = true;
    _notify();
    if (old != null) await api.release(old.clip);
    return filledName;
  }

  Future<void> detachReference() async {
    await stopPreview();
    stopRaw();
    if (_disposed) return;
    final clip = _region?.clip;
    _region = null;
    final cleanPrompt = description;
    _draftBacking = cleanPrompt.isEmpty
        ? const BuiltinDefaultBacking()
        : TextOnlyStyleBacking(cleanPrompt);
    _dirty = true;
    _notify();
    if (clip != null) await api.release(clip);
  }

  void stopRaw() {
    _rawPlayToken++;
    if (_playingRaw) {
      _playingRaw = false;
      _notify();
      unawaited(api.stop());
    }
  }

  Future<void> toggleRawPlayback() async {
    final currentRegion = _region;
    if (currentRegion == null || busyMedia || _saving) return;
    if (_playingRaw) {
      stopRaw();
      return;
    }
    final token = ++_rawPlayToken;
    _recorder.clearError();
    _playingRaw = true;
    _error = null;
    _notify();
    await stopPreview();
    if (_disposed || token != _rawPlayToken) return;
    try {
      await api.play(currentRegion);
      if (!_disposed && token == _rawPlayToken) {
        _playingRaw = false;
        _notify();
      }
    } on Exception {
      if (!_disposed && token == _rawPlayToken) {
        _playingRaw = false;
        _error = RoleEditorError.trimPlay;
        _notify();
      }
    }
  }

  Future<void> startRecording() async {
    if (busyMedia || _saving) return;
    stopRaw();
    _error = null;
    _notify();
    await stopPreview();
    if (_disposed) return;
    await _recorder.start();
  }

  Future<void> stopPreview() async {
    final active = _request != null;
    _request = null;
    _phase = PreviewPhase.ready;
    _amplitude = 0;
    if (active) await bridge.stopPreview();
  }

  String? validationError(AppStrings s) {
    final title = resolvedTitle(s);
    if (_promptText.trim().isNotEmpty && description.isEmpty) {
      return s.roleValidationInvalidPrompt;
    }
    if (title.runes.length > RoleLimits.maxNameChars) {
      return s.roleValidationNameTooLong;
    }
    if (_promptText.runes.length > RoleLimits.maxPromptChars) {
      return s.roleValidationPromptTooLong;
    }
    if (catalog.voices.any(
      (v) =>
          (v.title == title || s.voiceTitle(v) == title) &&
          (!editing || v.voiceId != initial!.voiceId),
    )) {
      return s.roleValidationDuplicateName;
    }
    if (!editing &&
        catalog.voices.where((v) => v.style!.custom).length >=
            RoleLimits.maxCustomRoles) {
      return s.roleValidationMaxRoles;
    }
    return null;
  }

  bool canSave(AppStrings s) =>
      validationError(s) == null &&
      !_saving &&
      !busyMedia &&
      (hasReferenceMedia || description.isNotEmpty);

  Future<void> listen() async {
    stopRaw();
    if (_phase.active) {
      final stop = stopPreview();
      _notify();
      await stop;
      return;
    }
    final id = --_nextId;
    _request = id;
    _phase = PreviewPhase.generating;
    _error = null;
    _notify();
    try {
      final hasMatching = hasMatchingDesignedAnchor;
      final hasRef = hasReferenceMedia;
      final isUnsavedDesign = !hasRef && !hasMatching;
      await bridge.startPreview(
        requestId: id,
        voiceId: hasRef || hasMatching ? source : catalog.baseSpeakerId,
        text: _sentence,
        speechRate: 1,
        controlPrompt: hasMatching ? '' : description,
        voiceDesign:
            catalog.canDesignAnchor && isUnsavedDesign && description.isNotEmpty,
      );
    } on Exception {
      if (!_disposed && _request == id) {
        _request = null;
        _phase = PreviewPhase.failed;
        _notify();
      }
    }
  }

  Future<bool> save(AppStrings s) async {
    if (!canSave(s)) return false;
    final title = resolvedTitle(s);
    stopRaw();
    _recorder.clearError();
    _saving = true;
    _error = null;
    _notify();
    try {
      await stopPreview();
      if (_disposed) return false;
      String saveSource;
      bool saveDesigned;
      if (hasReferenceMedia) {
        saveSource = source;
        saveDesigned = false;
      } else if (hasMatchingDesignedAnchor) {
        saveSource = source;
        saveDesigned = true;
      } else if (catalog.canDesignAnchor) {
        final designedSource = await api.design(description, title);
        if (_disposed) return false;
        saveSource = designedSource;
        saveDesigned = true;
        _draftBacking = DesignedAnchorBacking(
          designedSource.trim(),
          description,
        );
      } else {
        saveSource = '';
        saveDesigned = false;
      }
      await api.save(
        id: editing ? initial!.voiceId : null,
        name: title,
        prompt: description,
        source: saveSource,
        designed: saveDesigned,
        activate: !editing || catalog.activeId == initial!.voiceId,
      );
      return true;
    } on Exception {
      if (!_disposed) {
        _saving = false;
        _error = RoleEditorError.saveFailed;
        _notify();
      }
      return false;
    }
  }

  Future<void> prepareClose() async {
    if (_recorder.active) {
      await _recorder.cancel();
      if (_disposed) return;
    }
    stopRaw();
    await stopPreview();
  }

  void handleAppPaused() {
    if (_phase.active) {
      unawaited(stopPreview());
      _notify();
    }
    if (_playingRaw) stopRaw();
    if (_recorder.phase == InlineRecordPhase.recording) {
      unawaited(_recorder.cancel());
    }
  }

  @override
  void dispose() {
    _disposed = true;
    unawaited(_events?.cancel());
    _recorder.removeListener(_onRecorderChanged);
    _recorder.dispose();
    if (_playingRaw) unawaited(api.stop());
    if (_saving || _picking) unawaited(api.cancel());
    if (_region case final currentRegion?) {
      unawaited(api.release(currentRegion.clip));
    }
    unawaited(stopPreview());
    super.dispose();
  }
}
