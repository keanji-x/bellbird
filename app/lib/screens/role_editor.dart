import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/voice_models.dart';
import '../services/role_api.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/inline_voice_recorder.dart';
import '../widgets/voice_ribbon.dart';
import '../widgets/role_menu.dart';
import '../widgets/sheet_container.dart';
import 'role_trim.dart';

enum _AttachmentAction { retrim, rerecord, replaceFile, importAnchor }

class RoleEditor extends StatefulWidget {
  const RoleEditor({
    super.key,
    required this.api,
    required this.bridge,
    required this.palette,
    required this.catalog,
    required this.sentence,
    this.initial,
    this.copy = false,
  });
  final RoleApi api;
  final VoicePlatformBridge bridge;
  final MorandiPalette palette;
  final RoleCatalog catalog;
  final String sentence;
  final VoiceItem? initial;
  final bool copy;

  @override
  State<RoleEditor> createState() => _RoleEditorState();
}

class _RoleEditorState extends State<RoleEditor> with WidgetsBindingObserver {
  // Editor previews must never be interpreted as home playback, even after a quick pop.
  static int _nextId = 0;
  int? _request;
  StreamSubscription<PreviewPlaybackEvent>? _events;
  late final TextEditingController _name = TextEditingController();
  late final TextEditingController _prompt;
  bool _didInitName = false;
  static String _sanitizePrompt(String raw) => raw
      .replaceAll(RegExp(r'[()（）<>|\s\x00-\x1f\x7f-\x9f]+'), ' ')
      .trim();

  late String _sentence = widget.sentence;
  late String _source = widget.initial?.style?.source ?? '';
  late bool _designed =
      _source.isNotEmpty && (widget.initial?.style?.designed ?? false);
  late String _designedPrompt = _designed
      ? _sanitizePrompt(widget.initial?.style?.prompt ?? '')
      : '';
  late bool _dirty = widget.copy;
  VoiceRegion? _region;
  PreviewPhase _phase = PreviewPhase.ready;
  double _amplitude = 0;
  bool _saving = false;
  bool _picking = false;
  late final InlineVoiceRecordingController _recorder;
  bool _playingRaw = false;
  int _rawPlayToken = 0;
  String? _error;
  bool get _editing => widget.initial != null && !widget.copy;
  bool get _busyMedia => _picking || _recorder.active;
  bool get _hasReferenceMedia => _source.isNotEmpty && !_designed;
  bool get _hasMatchingDesignedAnchor =>
      _designed && _source.isNotEmpty && _description == _designedPrompt;
  String _resolvedTitle(AppStrings s) => _name.text.trim().isEmpty
      ? widget.catalog.nextName(format: s.newRoleName)
      : _name.text.trim();
  String get _description => _sanitizePrompt(_prompt.text);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _prompt = TextEditingController(text: widget.initial?.style?.prompt ?? '');
    _recorder = InlineVoiceRecordingController(
      api: widget.api,
      resolveRoleName: () => _resolvedTitle(AppStrings.of(context)),
      resolveClipName: () => AppStrings.of(context).recordingDefaultClipName,
      onEnrolled: _applyRecordedVoice,
    )..addListener(_onRecorderChanged);
    _events = widget.bridge.playbackEvents.listen(
      (event) {
        if (!mounted || event.requestId != _request) return;
        setState(() {
          _phase = event.failed
              ? PreviewPhase.failed
              : event.playing && !event.completed
              ? PreviewPhase.playing
              : PreviewPhase.ready;
          _amplitude = event.amplitude;
          if (!_phase.active) _request = null;
        });
      },
      onError: (_) {
        if (mounted && _request != null) {
          setState(() {
            _request = null;
            _phase = PreviewPhase.failed;
          });
        }
      },
    );
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!_didInitName) {
      _didInitName = true;
      final s = AppStrings.of(context);
      final original = widget.initial == null
          ? ''
          : s.voiceTitle(widget.initial!);
      _name.text = widget.copy ? s.copyRoleName(original) : original;
    }
  }

  void _onRecorderChanged() {
    if (mounted) setState(() {});
  }

  void _applyRecordedVoice(String source, VoiceRegion region) {
    if (!mounted) {
      unawaited(widget.api.release(region.clip));
      return;
    }
    final old = _region;
    setState(() {
      _region = region;
      _source = source;
      _designed = false;
      _designedPrompt = '';
      _dirty = true;
      _error = null;
    });
    if (old != null && old.clip != region.clip) {
      unawaited(widget.api.release(old.clip));
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused) {
      if (_phase.active) {
        setState(() {
          unawaited(_stop());
        });
      }
      if (_playingRaw) _stopRaw();
      if (_recorder.phase == InlineRecordPhase.recording) {
        unawaited(_recorder.cancel());
      }
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _events?.cancel();
    _recorder.removeListener(_onRecorderChanged);
    _recorder.dispose();
    if (_playingRaw) unawaited(widget.api.stop());
    if (_saving || _picking) unawaited(widget.api.cancel());
    if (_region case final region?) unawaited(widget.api.release(region.clip));
    unawaited(_stop());
    _name.dispose();
    _prompt.dispose();
    super.dispose();
  }

  void _stopRaw() {
    _rawPlayToken++;
    if (_playingRaw) {
      setState(() => _playingRaw = false);
      unawaited(widget.api.stop());
    }
  }

  Future<void> _toggleRawPlayback() async {
    final region = _region;
    if (region == null || _busyMedia || _saving) return;
    if (_playingRaw) {
      _stopRaw();
      return;
    }
    final token = ++_rawPlayToken;
    _recorder.clearError();
    setState(() {
      _playingRaw = true;
      _error = null;
    });
    await _stop();
    if (!mounted || token != _rawPlayToken) return;
    try {
      await widget.api.play(region);
      if (mounted && token == _rawPlayToken) {
        setState(() => _playingRaw = false);
      }
    } on Exception {
      if (mounted && token == _rawPlayToken) {
        setState(() {
          _playingRaw = false;
          _error = AppStrings.of(context).trimPlayError;
        });
      }
    }
  }

  Future<void> _startRecording() async {
    if (_busyMedia || _saving) return;
    FocusScope.of(context).unfocus();
    _stopRaw();
    setState(() => _error = null);
    await _stop();
    if (!mounted) return;
    await _recorder.start();
  }

  Future<void> _stop() async {
    final active = _request != null;
    _request = null;
    _phase = PreviewPhase.ready;
    _amplitude = 0;
    if (active) await widget.bridge.stopPreview();
  }

  void _changed(String value) {
    unawaited(_stop());
    _stopRaw();
    _recorder.clearError();
    setState(() {
      _dirty = true;
      _error = null;
    });
  }

  void _applyExample(String sample) {
    _prompt.value = TextEditingValue(
      text: sample,
      selection: TextSelection.collapsed(offset: sample.length),
    );
    _changed(sample);
  }

  String? _validation(AppStrings s) {
    final title = _resolvedTitle(s);
    if (_prompt.text.trim().isNotEmpty && _description.isEmpty) {
      return s.roleValidationInvalidPrompt;
    }
    if (title.runes.length > 24) return s.roleValidationNameTooLong;
    if (_prompt.text.runes.length > AppStrings.maxPromptChars) {
      return s.roleValidationPromptTooLong;
    }
    if (widget.catalog.voices.any(
      (v) =>
          (v.title == title || s.voiceTitle(v) == title) &&
          (!_editing || v.voiceId != widget.initial!.voiceId),
    )) {
      return s.roleValidationDuplicateName;
    }
    if (!_editing &&
        widget.catalog.voices.where((v) => v.style!.custom).length >= 24) {
      return s.roleValidationMaxRoles;
    }
    return null;
  }

  Future<void> _listen() async {
    FocusScope.of(context).unfocus();
    _stopRaw();
    if (_phase.active) {
      final stop = _stop();
      setState(() {});
      await stop;
      return;
    }
    final id = --_nextId;
    setState(() {
      _request = id;
      _phase = PreviewPhase.generating;
      _error = null;
    });
    try {
      final isUnsavedDesign =
          !_hasReferenceMedia && !_hasMatchingDesignedAnchor;
      await widget.bridge.startPreview(
        requestId: id,
        voiceId: _hasReferenceMedia || _hasMatchingDesignedAnchor
            ? _source
            : widget.catalog.baseSpeakerId,
        text: _sentence,
        speechRate: 1,
        controlPrompt: _hasMatchingDesignedAnchor ? '' : _description,
        voiceDesign: isUnsavedDesign && _description.isNotEmpty,
      );
    } on Exception {
      if (mounted && _request == id) {
        setState(() {
          _request = null;
          _phase = PreviewPhase.failed;
        });
      }
    }
  }

  Future<bool> _confirm(String title, String detail, String action) =>
      confirmRoleChange(
        context,
        widget.palette.surfaceFlat,
        title,
        detail,
        action,
        languageController: AppLanguageScope.maybeOf(context),
      );

  Future<void> _close() async {
    if (_saving) return;
    if (_recorder.active) {
      await _recorder.cancel();
      if (!mounted) return;
    }
    _stopRaw();
    await _stop();
    if (!mounted) return;
    final s = AppStrings.of(context);
    if (_dirty &&
        !await _confirm(
          s.discardChangesTitle,
          s.discardChangesDetail,
          s.discardAction,
        )) {
      return;
    }
    if (mounted) Navigator.of(context).pop();
  }

  Future<void> _save() async {
    final s = AppStrings.of(context);
    if (_saving ||
        _busyMedia ||
        _validation(s) != null ||
        (!_hasReferenceMedia && _description.isEmpty)) {
      return;
    }
    final title = _resolvedTitle(s);
    _stopRaw();
    _recorder.clearError();
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      await _stop();
      if (!mounted) return;
      String saveSource;
      bool saveDesigned;
      if (_hasReferenceMedia) {
        saveSource = _source;
        saveDesigned = false;
      } else if (_hasMatchingDesignedAnchor) {
        saveSource = _source;
        saveDesigned = true;
      } else {
        final designedSource = await widget.api.design(_description, title);
        if (!mounted) return;
        if (designedSource != null && designedSource.isNotEmpty) {
          saveSource = designedSource;
          saveDesigned = true;
          _source = designedSource;
          _designed = true;
          _designedPrompt = _description;
        } else {
          if (widget.catalog.canImport) {
            throw Exception('Voice design returned no anchor');
          }
          saveSource = '';
          saveDesigned = false;
        }
      }
      await widget.api.save(
        id: _editing ? widget.initial!.voiceId : null,
        name: title,
        prompt: _description,
        source: saveSource,
        designed: saveDesigned,
        activate:
            !_editing || widget.catalog.activeId == widget.initial!.voiceId,
      );
      if (mounted) Navigator.of(context).pop(true);
    } on Exception {
      if (mounted) {
        setState(() {
          _saving = false;
          _error = AppStrings.of(context).saveRoleFailedError;
        });
      }
    }
  }

  Widget _selectionTheme(Widget child) => TextSelectionTheme(
    data: TextSelectionThemeData(
      cursorColor: widget.palette.accent,
      selectionColor: widget.palette.accent.withValues(alpha: .24),
      selectionHandleColor: widget.palette.accent,
    ),
    child: child,
  );

  Future<void> _editSentence() async {
    if (_busyMedia || _saving) return;
    _stopRaw();
    await _stop();
    if (!mounted) return;
    setState(() {});
    final langController = AppLanguageScope.maybeOf(context);
    String text = _sentence;
    final value = await showModalBottomSheet<String>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      useSafeArea: true,
      builder: (ctx) {
        Widget buildSheet(BuildContext sheetCtx) {
          final s = AppStrings.of(sheetCtx);
          return Padding(
            padding: EdgeInsets.only(
              bottom: MediaQuery.viewInsetsOf(sheetCtx).bottom,
            ),
            child: SheetContainer(
              tint: widget.palette.surfaceFlat,
              title: s.editLineTitle,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  _selectionTheme(
                    TextFormField(
                      key: const Key('role_sentence_field'),
                      initialValue: text,
                      autofocus: true,
                      maxLines: 3,
                      onChanged: (v) => text = v,
                      decoration: InputDecoration(
                        hintText: s.editLineHint,
                        border: InputBorder.none,
                      ),
                    ),
                  ),
                  Align(
                    alignment: Alignment.centerRight,
                    child: TextButton(
                      style: TextButton.styleFrom(
                        foregroundColor: widget.palette.accent,
                      ),
                      onPressed: () {
                        if (text.trim().isNotEmpty) {
                          Navigator.pop(sheetCtx, text.trim());
                        }
                      },
                      child: Text(s.doneAction),
                    ),
                  ),
                ],
              ),
            ),
          );
        }

        if (langController == null) return buildSheet(ctx);
        return AppLanguageScope(
          controller: langController,
          child: Builder(builder: buildSheet),
        );
      },
    );
    if (value != null && mounted) setState(() => _sentence = value);
  }

  Future<void> _attachmentOptions() async {
    _stopRaw();
    await _stop();
    if (!mounted) return;
    setState(() {});
    final langController = AppLanguageScope.maybeOf(context);
    final hasClip = _region != null;
    final action = await showModalBottomSheet<_AttachmentAction>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) {
        Widget buildSheet(BuildContext sheetCtx) {
          final s = AppStrings.of(sheetCtx);
          final options = [
            if (hasClip)
              (
                s.retrimAction,
                Icons.content_cut_rounded,
                _AttachmentAction.retrim,
              ),
            (
              hasClip ? s.rerecordVoiceAction : s.recordVoiceAction,
              Icons.mic_none_rounded,
              _AttachmentAction.rerecord,
            ),
            (
              s.replaceFileAction,
              Icons.folder_open_rounded,
              _AttachmentAction.replaceFile,
            ),
            (
              s.importAnchorAction,
              Icons.audio_file_outlined,
              _AttachmentAction.importAnchor,
            ),
          ];
          return SheetContainer(
            title: s.referenceAudioTitle,
            tint: widget.palette.surfaceFlat,
            child: Material(
              color: Colors.transparent,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  for (final (label, icon, act) in options)
                    ListTile(
                      leading: Icon(icon, color: widget.palette.accent),
                      title: Text(
                        label,
                        style: const TextStyle(color: sheetInk),
                      ),
                      onTap: () => Navigator.pop(sheetCtx, act),
                    ),
                ],
              ),
            ),
          );
        }

        if (langController == null) return buildSheet(ctx);
        return AppLanguageScope(
          controller: langController,
          child: Builder(builder: buildSheet),
        );
      },
    );
    if (!mounted || action == null) return;
    switch (action) {
      case _AttachmentAction.retrim:
        await _import(replace: false);
      case _AttachmentAction.rerecord:
        await _startRecording();
      case _AttachmentAction.replaceFile:
        await _import(replace: true);
      case _AttachmentAction.importAnchor:
        await _importAnchor();
    }
  }

  Future<void> _import({bool replace = false}) async {
    if (_busyMedia) return;
    FocusScope.of(context).unfocus();
    _stopRaw();
    final langController = AppLanguageScope.maybeOf(context);
    final resolvedTitle = _resolvedTitle(AppStrings.of(context));
    _recorder.clearError();
    setState(() {
      _picking = true;
      _error = null;
    });
    final old = _region;
    ReferenceClip? clip;
    try {
      await _stop();
      clip = replace
          ? await widget.api.pick()
          : old?.clip ?? await widget.api.pick();
      if (!mounted ||
          clip == null ||
          ModalRoute.of(context)?.isCurrent != true) {
        return;
      }
      final result = await Navigator.push<ImportedVoice>(
        context,
        MaterialPageRoute(
          builder: (_) {
            final page = RoleTrim(
              api: widget.api,
              palette: widget.palette,
              clip: clip!,
              initial: replace ? null : old,
              name: resolvedTitle,
            );
            return langController == null
                ? page
                : AppLanguageScope(controller: langController, child: page);
          },
        ),
      );
      if (!mounted || result == null) return;
      setState(() {
        _region = result.region;
        _source = result.source;
        _designed = false;
        _designedPrompt = '';
        _dirty = true;
      });
      if (replace && old != null) await widget.api.release(old.clip);
    } on PlatformException catch (e) {
      if (mounted && e.code != 'CANCELLED') {
        final s = AppStrings.of(context);
        setState(() {
          _error = e.code == 'NO_SPEECH'
              ? s.importNoSpeechError
              : s.importReadFailedError;
        });
      }
    } finally {
      if (clip != null && clip != _region?.clip) await widget.api.release(clip);
      if (mounted) setState(() => _picking = false);
    }
  }

  Future<void> _importAnchor() async {
    if (_busyMedia) return;
    FocusScope.of(context).unfocus();
    _stopRaw();
    _recorder.clearError();
    setState(() {
      _picking = true;
      _error = null;
    });
    final old = _region;
    try {
      await _stop();
      final nameHint = _name.text.trim().isEmpty ? null : _name.text.trim();
      final imported = await widget.api.importAnchorWav(name: nameHint);
      if (!mounted || imported == null) return;
      setState(() {
        _region = null;
        _source = imported.voiceId;
        _designed = false;
        _designedPrompt = '';
        if (_name.text.trim().isEmpty && imported.displayName.isNotEmpty) {
          _name.text = imported.displayName;
        }
        _dirty = true;
      });
      if (old != null) await widget.api.release(old.clip);
    } on PlatformException catch (e) {
      if (mounted && e.code != 'CANCELLED') {
        setState(() {
          _error = AppStrings.of(context).importAnchorFailedError;
        });
      }
    } finally {
      if (mounted) setState(() => _picking = false);
    }
  }

  Future<void> _detach() async {
    final s = AppStrings.of(context);
    if (!await _confirm(
          s.removeReferenceTitle,
          s.removeReferenceDetail,
          s.removeAction,
        ) ||
        !mounted) {
      return;
    }
    await _stop();
    _stopRaw();
    if (!mounted) return;
    final clip = _region?.clip;
    setState(() {
      _region = null;
      _source = '';
      _designed = false;
      _designedPrompt = '';
      _dirty = true;
    });
    if (clip != null) await widget.api.release(clip);
  }

  Widget _promptGuide(MorandiPalette palette, AppStrings s) {
    final hasSource = _hasReferenceMedia;
    final formula = hasSource
        ? s.roleGuideCloneFormula
        : s.roleGuideDesignFormula;
    final examples = hasSource ? s.roleCloneExamples : s.roleDesignExamples;
    final subtle = palette.ink.withValues(alpha: .52);

    return Padding(
      key: const Key('role_prompt_guide'),
      padding: const EdgeInsets.only(top: 10),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            formula,
            style: TextStyle(fontSize: 12.5, height: 1.4, color: subtle),
          ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              for (final sample in examples)
                Material(
                  type: MaterialType.transparency,
                  child: InkWell(
                    borderRadius: BorderRadius.circular(14),
                    onTap: _saving ? null : () => _applyExample(sample),
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 6,
                      ),
                      decoration: BoxDecoration(
                        color: palette.ink.withValues(alpha: .075),
                        borderRadius: BorderRadius.circular(14),
                      ),
                      child: Text(
                        sample,
                        style: TextStyle(
                          fontSize: 13,
                          height: 1.35,
                          color: palette.ink.withValues(alpha: .82),
                        ),
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _attachment(AppStrings s) {
    final palette = widget.palette;
    final color = palette.accent;
    final clip = _region;
    if (_recorder.visible) {
      return InlineVoiceRecorderCard(
        palette: palette,
        cloning: _recorder.phase == InlineRecordPhase.cloning,
        elapsedMs: _recorder.elapsedMs,
        maxDurationMs: _recorder.maxDurationMs,
        levels: _recorder.levels,
        onCancel: _recorder.cancel,
        onFinish: _recorder.canFinish ? _recorder.finish : null,
      );
    }
    if (!_hasReferenceMedia) {
      if (!widget.catalog.canImport) return const SizedBox.shrink();
      return Wrap(
        spacing: 10,
        runSpacing: 8,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          TextButton.icon(
            key: const Key('role_record'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 9),
              backgroundColor: color.withValues(alpha: 0.14),
              foregroundColor: color,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
              ),
            ),
            onPressed: _busyMedia || _saving ? null : _startRecording,
            icon: const Icon(Icons.mic_none_rounded, size: 19),
            label: Text(
              s.recordVoiceAction,
              style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w500),
            ),
          ),
          TextButton.icon(
            key: const Key('role_import'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 9),
              foregroundColor: color.withValues(alpha: 0.9),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
              ),
            ),
            onPressed: _busyMedia || _saving ? null : _import,
            icon: const Icon(Icons.attach_file_rounded, size: 19),
            label: Text(
              _picking ? s.importLoadingLabel : s.importAudioVideoLabel,
              style: const TextStyle(fontSize: 14),
            ),
          ),
          TextButton.icon(
            key: const Key('role_import_anchor'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 9),
              foregroundColor: color.withValues(alpha: 0.9),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
              ),
            ),
            onPressed: _busyMedia || _saving ? null : _importAnchor,
            icon: const Icon(Icons.audio_file_outlined, size: 19),
            label: Text(
              s.importAnchorAction,
              style: const TextStyle(fontSize: 14),
            ),
          ),
        ],
      );
    }
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 4, 4, 4),
      decoration: BoxDecoration(
        color: palette.ink.withValues(alpha: 0.075),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          Icon(
            clip?.clip.isRecording == true
                ? Icons.mic_rounded
                : Icons.graphic_eq_rounded,
            size: 18,
            color: color,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Align(
              alignment: Alignment.centerLeft,
              child: TextButton(
                key: const Key('role_attachment'),
                onPressed: widget.catalog.canImport && !_busyMedia && !_saving
                    ? _attachmentOptions
                    : null,
                style: TextButton.styleFrom(
                  padding: EdgeInsets.zero,
                  minimumSize: const Size(0, 38),
                  foregroundColor: palette.ink,
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Flexible(
                      child: Text(
                        clip?.clip.name ??
                            (widget.catalog.canImport
                                ? s.replaceReferenceLabel
                                : s.savedVoiceLabel),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontSize: 14,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ),
                    if (clip != null)
                      Text(
                        s.clipDurationLabel(
                          (clip.duration / 1000).toStringAsFixed(1),
                        ),
                        style: TextStyle(fontSize: 12, color: color),
                      ),
                  ],
                ),
              ),
            ),
          ),
          if (clip != null)
            IconButton(
              key: const Key('role_attachment_play'),
              tooltip: _playingRaw
                  ? s.stopOriginalTooltip
                  : s.playOriginalTooltip,
              onPressed: _busyMedia || _saving ? null : _toggleRawPlayback,
              visualDensity: VisualDensity.compact,
              icon: Icon(
                _playingRaw
                    ? Icons.stop_rounded
                    : Icons.play_arrow_rounded,
                size: 20,
                color: color,
              ),
            ),
          IconButton(
            tooltip: s.removeReferenceTooltip,
            onPressed: _busyMedia || _saving ? null : _detach,
            visualDensity: VisualDensity.compact,
            icon: Icon(
              Icons.close_rounded,
              size: 18,
              color: palette.ink.withValues(alpha: 0.65),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final palette = widget.palette;
    final length = _prompt.text.runes.length;
    final validationError = _validation(s);
    final recorderError = _recorder.errorMessage(s);
    final message = validationError ?? _error ?? recorderError;
    final showOpenSettings =
        validationError == null &&
        _error == null &&
        _recorder.permissionPermanentlyDenied;
    final canSave =
        validationError == null &&
        !_saving &&
        !_busyMedia &&
        (_hasReferenceMedia || _description.isNotEmpty);
    final hint = palette.ink.withValues(alpha: .59);
    return PopScope<bool>(
      canPop: !_dirty && !_saving && !_recorder.active,
      onPopInvokedWithResult: (popped, _) {
        if (!popped) unawaited(_close());
      },
      child: _selectionTheme(
        Scaffold(
          backgroundColor: palette.surfaceBottom,
          body: DecoratedBox(
            decoration: BoxDecoration(gradient: palette.editorGradient),
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 14),
                    child: Row(
                      children: [
                        SizedBox(
                          width: 68,
                          child: Align(
                            alignment: Alignment.centerLeft,
                            child: IconButton(
                              tooltip: s.backTooltip,
                              onPressed: _close,
                              icon: const Icon(
                                Icons.arrow_back_ios_new_rounded,
                                size: 19,
                              ),
                            ),
                          ),
                        ),
                        Expanded(
                          child: Text(
                            _editing ? s.editRoleTitle : s.newRoleTitle,
                            textAlign: TextAlign.center,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              fontSize: 15,
                              color: palette.ink.withValues(alpha: .86),
                              letterSpacing: .5,
                            ),
                          ),
                        ),
                        SizedBox(
                          width: 68,
                          child: TextButton(
                            key: const Key('role_save'),
                            onPressed: canSave ? _save : null,
                            style: TextButton.styleFrom(
                              padding: EdgeInsets.zero,
                              foregroundColor: palette.accent,
                            ),
                            child: _saving
                                ? SizedBox.square(
                                    dimension: 18,
                                    child: CircularProgressIndicator(
                                      color: palette.accent,
                                      strokeWidth: 2,
                                      semanticsLabel: s.savingSemantics,
                                    ),
                                  )
                                : FittedBox(
                                    fit: BoxFit.scaleDown,
                                    child: Text(
                                      s.saveAction,
                                      style: const TextStyle(fontSize: 16),
                                    ),
                                  ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: LayoutBuilder(
                      builder: (ctx, bounds) => SingleChildScrollView(
                        keyboardDismissBehavior:
                            ScrollViewKeyboardDismissBehavior.onDrag,
                        padding: const EdgeInsets.symmetric(horizontal: 29),
                        child: ConstrainedBox(
                          constraints: BoxConstraints(
                            minHeight: bounds.maxHeight,
                          ),
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  SizedBox(
                                    height: bounds.maxHeight > 500 ? 54 : 20,
                                  ),
                                  TextField(
                                    key: const Key('role_name'),
                                    controller: _name,
                                    onChanged: _changed,
                                    readOnly: _saving || _recorder.active,
                                    textInputAction: TextInputAction.next,
                                    cursorColor: palette.accent,
                                    style: TextStyle(
                                      fontSize: 28,
                                      fontWeight: FontWeight.w500,
                                      color: palette.ink,
                                    ),
                                    decoration: InputDecoration(
                                      hintText: s.roleNameHint,
                                      hintStyle: TextStyle(color: hint),
                                      border: InputBorder.none,
                                      contentPadding: EdgeInsets.zero,
                                    ),
                                  ),
                                  const SizedBox(height: 15),
                                  TextField(
                                    key: const Key('role_prompt'),
                                    controller: _prompt,
                                    onChanged: _changed,
                                    readOnly: _saving || _recorder.active,
                                    maxLines: null,
                                    minLines: 1,
                                    cursorColor: palette.accent,
                                    style: TextStyle(
                                      fontSize: 18,
                                      height: 1.9,
                                      color: palette.ink,
                                      letterSpacing: .5,
                                    ),
                                    decoration: InputDecoration(
                                      hintText: !_hasReferenceMedia
                                          ? s.rolePromptDesignHint
                                          : s.rolePromptCloneHint,
                                      hintStyle: TextStyle(color: hint),
                                      border: InputBorder.none,
                                      contentPadding: EdgeInsets.zero,
                                    ),
                                  ),
                                  if (_prompt.text.trim().isEmpty &&
                                      !_recorder.visible)
                                    _promptGuide(palette, s),
                                  if (length >= 25)
                                    Align(
                                      alignment: Alignment.centerRight,
                                      child: Text(
                                        '$length / ${AppStrings.maxPromptChars}',
                                        style: TextStyle(
                                          fontSize: 12,
                                          color: hint,
                                        ),
                                      ),
                                    ),
                                  const SizedBox(height: 16),
                                  _attachment(s),
                                  if (message != null)
                                    Padding(
                                      padding: const EdgeInsets.only(top: 10),
                                      child: Wrap(
                                        spacing: 8,
                                        runSpacing: 4,
                                        crossAxisAlignment:
                                            WrapCrossAlignment.center,
                                        children: [
                                          Text(
                                            message,
                                            style: const TextStyle(
                                              fontSize: 13,
                                              color: Color(0xffffbcaa),
                                            ),
                                          ),
                                          if (showOpenSettings)
                                            TextButton(
                                              key: const Key(
                                                'record_open_settings',
                                              ),
                                              onPressed:
                                                  widget.api.openAppSettings,
                                              style: TextButton.styleFrom(
                                                padding: EdgeInsets.zero,
                                                minimumSize: const Size(0, 28),
                                                foregroundColor: palette.accent,
                                                tapTargetSize:
                                                    MaterialTapTargetSize
                                                        .shrinkWrap,
                                              ),
                                              child: Text(
                                                s.openSettingsAction,
                                                style: const TextStyle(
                                                  fontSize: 13,
                                                  decoration:
                                                      TextDecoration.underline,
                                                ),
                                              ),
                                            ),
                                        ],
                                      ),
                                    ),
                                ],
                              ),
                              Padding(
                                padding: EdgeInsets.only(
                                  top: 32,
                                  bottom: bounds.maxHeight > 500 ? 70 : 16,
                                ),
                                child: Column(
                                  children: [
                                    TextButton(
                                      key: const Key('role_sentence'),
                                      onPressed: _busyMedia || _saving
                                          ? null
                                          : _editSentence,
                                      style: TextButton.styleFrom(
                                        foregroundColor: palette.ink,
                                        padding: EdgeInsets.zero,
                                      ),
                                      child: Row(
                                        mainAxisAlignment:
                                            MainAxisAlignment.center,
                                        children: [
                                          Flexible(
                                            child: Text(
                                              _sentence,
                                              maxLines: 2,
                                              overflow: TextOverflow.ellipsis,
                                              textAlign: TextAlign.center,
                                              style: const TextStyle(
                                                fontSize: 16,
                                                fontWeight: FontWeight.w400,
                                                letterSpacing: .4,
                                              ),
                                            ),
                                          ),
                                          const SizedBox(width: 7),
                                          Icon(
                                            Icons.edit_outlined,
                                            size: 14,
                                            color: hint,
                                          ),
                                        ],
                                      ),
                                    ),
                                    VoiceRibbon(
                                      palette: palette,
                                      phase: _phase,
                                      amplitude: _amplitude,
                                      onTap:
                                          _saving ||
                                              _busyMedia ||
                                              length >
                                                  AppStrings.maxPromptChars ||
                                              (_prompt.text.trim().isNotEmpty &&
                                                  _description.isEmpty)
                                          ? null
                                          : _listen,
                                    ),
                                    if (_phase == PreviewPhase.failed)
                                      Text(
                                        s.rolePreviewFailedHint,
                                        style: TextStyle(
                                          color: palette.inkSecondary,
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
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
}
