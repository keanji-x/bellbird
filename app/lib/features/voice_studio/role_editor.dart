import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'role_editor_controller.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import 'role_api.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import 'inline_voice_recorder.dart';
import 'role_menu.dart';
import '../../core/design/sheet_container.dart';
import '../../core/design/voice_ribbon.dart';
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
  late final TextEditingController _name = TextEditingController();
  late final TextEditingController _prompt = TextEditingController(
    text: widget.initial?.style?.prompt ?? '',
  );
  late final RoleEditorController _ctrl;
  bool _didInitName = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _ctrl = RoleEditorController(
      api: widget.api,
      bridge: widget.bridge,
      catalog: widget.catalog,
      sentence: widget.sentence,
      initial: widget.initial,
      copy: widget.copy,
      resolveRoleName: () => _ctrl.resolvedTitle(AppStrings.of(context)),
      resolveClipName: () => AppStrings.of(context).recordingDefaultClipName,
    )..addListener(_onControllerChanged);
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
      final initialName = widget.copy ? s.copyRoleName(original) : original;
      _name.text = initialName;
      _ctrl.initializeName(initialName);
    }
  }

  void _onControllerChanged() {
    if (mounted) setState(() {});
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused) _ctrl.handleAppPaused();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _ctrl.removeListener(_onControllerChanged);
    _ctrl.dispose();
    _name.dispose();
    _prompt.dispose();
    super.dispose();
  }

  void _applyExample(String sample) {
    _prompt.value = TextEditingValue(
      text: sample,
      selection: TextSelection.collapsed(offset: sample.length),
    );
    _ctrl.markChanged(prompt: sample);
  }

  Future<void> _startRecording() async {
    if (_ctrl.busyMedia || _ctrl.saving) return;
    FocusScope.of(context).unfocus();
    await _ctrl.startRecording();
  }

  Future<void> _listen() async {
    FocusScope.of(context).unfocus();
    await _ctrl.listen();
  }

  Future<bool> _confirm(String title, String detail, String action) =>
      confirmRoleChange(
        context,
        widget.palette,
        title,
        detail,
        action,
        languageController: AppLanguageScope.maybeOf(context),
      );

  Future<void> _close() async {
    if (_ctrl.saving) return;
    await _ctrl.prepareClose();
    if (!mounted) return;
    final s = AppStrings.of(context);
    if (_ctrl.dirty &&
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
    final saved = await _ctrl.save(AppStrings.of(context));
    if (saved && mounted) Navigator.of(context).pop(true);
  }

  Widget _selectionTheme(Widget child) => TextSelectionTheme(
    data: TextSelectionThemeData(
      cursorColor: widget.palette.accent,
      selectionColor: widget.palette.accent.withValues(alpha: .24),
      selectionHandleColor: widget.palette.accent,
    ),
    child: child,
  );

  Widget _wrapLanguageScope(BuildContext ctx, Widget Function(BuildContext) fn) {
    final langController = AppLanguageScope.maybeOf(context);
    if (langController == null) return fn(ctx);
    return AppLanguageScope(controller: langController, child: Builder(builder: fn));
  }

  Future<void> _editSentence() async {
    if (_ctrl.busyMedia || _ctrl.saving) return;
    _ctrl.stopRaw();
    await _ctrl.stopPreview();
    if (!mounted) return;
    setState(() {});
    var text = _ctrl.sentence;
    final value = await showModalBottomSheet<String>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      useSafeArea: true,
      builder: (ctx) => _wrapLanguageScope(ctx, (sheetCtx) {
        final s = AppStrings.of(sheetCtx);
        final pal = widget.palette;
        return Padding(
          padding: EdgeInsets.only(bottom: MediaQuery.viewInsetsOf(sheetCtx).bottom),
          child: BraunSheetScaffold(
            palette: pal,
            title: s.editLineTitle,
            primaryButtonLabel: s.doneAction,
            onPrimaryPressed: () {
              if (text.trim().isNotEmpty) {
                Navigator.pop(sheetCtx, text.trim());
              }
            },
            child: _selectionTheme(
              BraunEtchedField(
                palette: pal,
                fieldKey: const Key('role_sentence_field'),
                initialValue: text,
                hintText: s.editLineHint,
                maxLines: 3,
                minLines: 2,
                onChanged: (v) => text = v,
              ),
            ),
          ),
        );
      }),
    );
    if (value != null && mounted) _ctrl.setSentence(value);
  }

  Future<void> _attachmentOptions() async {
    _ctrl.stopRaw();
    await _ctrl.stopPreview();
    if (!mounted) return;
    setState(() {});
    final hasClip = _ctrl.region != null;
    final action = await showModalBottomSheet<_AttachmentAction>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) => _wrapLanguageScope(ctx, (sheetCtx) {
        final s = AppStrings.of(sheetCtx);
        final options = [
          if (hasClip) (s.retrimAction, Icons.content_cut_rounded, _AttachmentAction.retrim),
          (
            hasClip ? s.rerecordVoiceAction : s.recordVoiceAction,
            Icons.mic_none_rounded,
            _AttachmentAction.rerecord,
          ),
          (s.replaceFileAction, Icons.folder_open_rounded, _AttachmentAction.replaceFile),
          (s.importAnchorAction, Icons.audio_file_outlined, _AttachmentAction.importAnchor),
        ];
        return BraunSheetScaffold(
          palette: widget.palette,
          title: s.referenceAudioTitle,
          child: Material(
            type: MaterialType.transparency,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                for (final (label, icon, act) in options)
                  BraunEtchedRow(
                    palette: widget.palette,
                    title: label,
                    leading: Icon(icon, size: 19, color: widget.palette.accent),
                    showChevron: true,
                    onTap: () => Navigator.pop(sheetCtx, act),
                  ),
              ],
            ),
          ),
        );
      }),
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
    if (_ctrl.busyMedia) return;
    FocusScope.of(context).unfocus();
    _ctrl.stopRaw();
    final langController = AppLanguageScope.maybeOf(context);
    final resolvedTitle = _ctrl.resolvedTitle(AppStrings.of(context));
    _ctrl.setPicking(true);
    final old = _ctrl.region;
    ReferenceClip? clip;
    try {
      await _ctrl.stopPreview();
      clip = replace ? await widget.api.pick() : old?.clip ?? await widget.api.pick();
      if (!mounted || clip == null || ModalRoute.of(context)?.isCurrent != true) return;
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
      await _ctrl.applyTrimmedVoice(result.region, result.source, releasePrevious: replace);
    } on PlatformException catch (e) {
      if (mounted && e.code != 'CANCELLED') {
        _ctrl.setError(
          e.code == 'NO_SPEECH' ? RoleEditorError.importNoSpeech : RoleEditorError.importReadFailed,
        );
      }
    } finally {
      if (clip != null && clip != _ctrl.region?.clip) await widget.api.release(clip);
      if (mounted) _ctrl.setPicking(false);
    }
  }

  Future<void> _importAnchor() async {
    if (_ctrl.busyMedia) return;
    FocusScope.of(context).unfocus();
    _ctrl.stopRaw();
    _ctrl.setPicking(true);
    try {
      await _ctrl.stopPreview();
      final nameHint = _name.text.trim().isEmpty ? null : _name.text.trim();
      final imported = await widget.api.importAnchorWav(name: nameHint);
      if (!mounted || imported == null) return;
      final filled = await _ctrl.applyImportedAnchor(
        imported.voiceId,
        displayName: imported.displayName,
      );
      if (filled && mounted) _name.text = imported.displayName;
    } on PlatformException catch (e) {
      if (mounted && e.code != 'CANCELLED') _ctrl.setError(RoleEditorError.importAnchorFailed);
    } finally {
      if (mounted) _ctrl.setPicking(false);
    }
  }

  Future<void> _detach() async {
    final s = AppStrings.of(context);
    if (!await _confirm(s.removeReferenceTitle, s.removeReferenceDetail, s.removeAction) ||
        !mounted) {
      return;
    }
    await _ctrl.detachReference();
  }

  Widget _promptGuide(MorandiPalette palette, AppStrings s) {
    final hasSource = _ctrl.hasReferenceMedia;
    final examples = hasSource ? s.roleCloneExamples : s.roleDesignExamples;
    return Padding(
      key: const Key('role_prompt_guide'),
      padding: const EdgeInsets.only(top: 6),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            hasSource ? s.roleGuideCloneFormula : s.roleGuideDesignFormula,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              fontSize: 11.5,
              fontWeight: FontWeight.w500,
              height: 1.25,
              letterSpacing: 0.2,
              color: palette.inkSecondary,
            ),
          ),
          const SizedBox(height: 2),
          SizedBox(
            height: 32,
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  for (var i = 0; i < examples.length; i++) ...[
                    if (i > 0)
                      Container(
                        width: 0.8,
                        height: 13,
                        margin: const EdgeInsets.symmetric(horizontal: 10),
                        color: palette.hairline,
                      ),
                    InkWell(
                      onTap: _ctrl.saving
                          ? null
                          : () => _applyExample(examples[i]),
                      child: Container(
                        height: 32,
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          border: Border(
                            bottom: BorderSide(
                              color: palette.hairline,
                              width: 0.8,
                            ),
                          ),
                        ),
                        child: Text(
                          examples[i],
                          maxLines: 1,
                          style: TextStyle(
                            fontSize: 12.5,
                            height: 1.2,
                            color: palette.inkSecondary,
                          ),
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _attachment(AppStrings s) {
    final palette = widget.palette;
    final color = palette.accent;
    final clip = _ctrl.region;
    final recorder = _ctrl.recorder;
    if (recorder.visible) {
      return InlineVoiceRecorderCard(
        palette: palette,
        cloning: recorder.phase == InlineRecordPhase.cloning,
        elapsedMs: recorder.elapsedMs,
        maxDurationMs: recorder.maxDurationMs,
        levels: recorder.levels,
        onCancel: recorder.cancel,
        onFinish: recorder.canFinish ? recorder.finish : null,
      );
    }
    if (!_ctrl.hasReferenceMedia) {
      if (!widget.catalog.canImport) return const SizedBox.shrink();
      final disabled = _ctrl.busyMedia || _ctrl.saving;
      return Wrap(
        spacing: 8,
        runSpacing: 4,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          TextButton.icon(
            key: const Key('role_record'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              minimumSize: const Size(0, 38),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              backgroundColor: color.withValues(alpha: 0.14),
              foregroundColor: color,
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
            ),
            onPressed: disabled ? null : _startRecording,
            icon: const Icon(Icons.mic_none_rounded, size: 18),
            label: Text(
              s.recordVoiceAction,
              style: const TextStyle(fontSize: 13.5, fontWeight: FontWeight.w500),
            ),
          ),
          TextButton.icon(
            key: const Key('role_import'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
              minimumSize: const Size(0, 38),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              foregroundColor: color.withValues(alpha: 0.9),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
            ),
            onPressed: disabled ? null : _import,
            icon: const Icon(Icons.attach_file_rounded, size: 18),
            label: Text(
              _ctrl.picking ? s.importLoadingLabel : s.importAudioVideoLabel,
              style: const TextStyle(fontSize: 13.5),
            ),
          ),
          TextButton.icon(
            key: const Key('role_import_anchor'),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
              minimumSize: const Size(0, 38),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              foregroundColor: color.withValues(alpha: 0.9),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
            ),
            onPressed: disabled ? null : _importAnchor,
            icon: const Icon(Icons.audio_file_outlined, size: 18),
            label: Text(
              s.importAnchorAction,
              style: const TextStyle(fontSize: 13.5),
            ),
          ),
        ],
      );
    }
    final disabled = _ctrl.busyMedia || _ctrl.saving;
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 4, 4, 4),
      decoration: BoxDecoration(
        color: palette.ink.withValues(alpha: 0.075),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          Icon(
            clip?.clip.isRecording == true ? Icons.mic_rounded : Icons.graphic_eq_rounded,
            size: 18,
            color: color,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Align(
              alignment: Alignment.centerLeft,
              child: TextButton(
                key: const Key('role_attachment'),
                onPressed: widget.catalog.canImport && !disabled ? _attachmentOptions : null,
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
                            (widget.catalog.canImport ? s.replaceReferenceLabel : s.savedVoiceLabel),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w500),
                      ),
                    ),
                    if (clip != null)
                      Text(
                        s.clipDurationLabel((clip.duration / 1000).toStringAsFixed(1)),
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
              tooltip: _ctrl.playingRaw ? s.stopOriginalTooltip : s.playOriginalTooltip,
              onPressed: disabled ? null : _ctrl.toggleRawPlayback,
              visualDensity: VisualDensity.compact,
              icon: Icon(
                _ctrl.playingRaw ? Icons.stop_rounded : Icons.play_arrow_rounded,
                size: 20,
                color: color,
              ),
            ),
          IconButton(
            tooltip: s.removeReferenceTooltip,
            onPressed: disabled ? null : _detach,
            visualDensity: VisualDensity.compact,
            icon: Icon(Icons.close_rounded, size: 18, color: palette.ink.withValues(alpha: 0.65)),
          ),
        ],
      ),
    );
  }

  Widget _previewFooter(AppStrings s, MorandiPalette palette) {
    return Padding(
      padding: const EdgeInsets.only(top: 12, bottom: 2),
      child: Column(
        children: [
          TextButton(
            key: const Key('role_sentence'),
            onPressed: _ctrl.busyMedia || _ctrl.saving ? null : _editSentence,
            style: TextButton.styleFrom(
              foregroundColor: palette.ink,
              padding: EdgeInsets.zero,
            ),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Flexible(
                  child: Text(
                    _ctrl.sentence,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      color: palette.ink,
                      fontSize: 15,
                      fontWeight: FontWeight.w400,
                      letterSpacing: .3,
                    ),
                  ),
                ),
                const SizedBox(width: 7),
                Icon(Icons.edit_outlined, size: 14, color: palette.iconMuted),
              ],
            ),
          ),
          VoiceRibbon(
            palette: palette,
            phase: _ctrl.phase,
            amplitude: _ctrl.amplitude,
            onTap: _ctrl.canPreview ? _listen : null,
          ),
          if (_ctrl.phase == PreviewPhase.failed)
            Text(
              s.rolePreviewFailedHint,
              style: TextStyle(color: palette.iconMuted, fontSize: 12.5),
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
    final validationError = _ctrl.validationError(s);
    final err = _ctrl.errorMessage(s);
    final message = validationError ?? err ?? _ctrl.recorder.errorMessage(s);
    final showOpenSettings =
        validationError == null &&
        err == null &&
        _ctrl.recorder.permissionPermanentlyDenied;
    final canSave = _ctrl.canSave(s);
    final readOnly = _ctrl.saving || _ctrl.recorder.active;
    final errorColor = palette.danger;

    return PopScope<bool>(
      canPop: !_ctrl.dirty && !_ctrl.saving && !_ctrl.recorder.active,
      onPopInvokedWithResult: (popped, _) {
        if (!popped) unawaited(_close());
      },
      child: _selectionTheme(
        Padding(
          padding: EdgeInsets.only(
            bottom: MediaQuery.viewInsetsOf(context).bottom,
          ),
          child: BraunSheetScaffold(
            palette: palette,
            title: _ctrl.editing ? s.editRoleTitle : s.newRoleTitle,
            onClose: _close,
            primaryButtonLabel: _ctrl.saving ? s.savingSemantics : s.saveAction,
            primaryButtonKey: const Key('role_save'),
            primaryEnabled: canSave,
            primaryBusy: _ctrl.saving,
            onPrimaryPressed: canSave ? _save : null,
            maxHeightFactor: 0.92,
            contentPadding: const EdgeInsets.symmetric(
              horizontal: 20,
              vertical: 10,
            ),
            child: Material(
              type: MaterialType.transparency,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  BraunEtchedField(
                    palette: palette,
                    fieldKey: const Key('role_name'),
                    label: s.roleNameHint,
                    controller: _name,
                    readOnly: readOnly,
                    hintText: s.roleNameHint,
                    textInputAction: TextInputAction.next,
                    onChanged: (v) => _ctrl.markChanged(name: v),
                  ),
                  const SizedBox(height: 8),
                  BraunEtchedField(
                    palette: palette,
                    fieldKey: const Key('role_prompt'),
                    label: !_ctrl.hasReferenceMedia
                        ? s.rolePromptDesignHint
                        : s.rolePromptCloneHint,
                    trailingActionLabel: length >= 25
                        ? '$length / ${RoleLimits.maxPromptChars}'
                        : null,
                    controller: _prompt,
                    readOnly: readOnly,
                    maxLines: 3,
                    minLines: 1,
                    hintText: !_ctrl.hasReferenceMedia
                        ? s.rolePromptDesignHint
                        : s.rolePromptCloneHint,
                    onChanged: (v) => _ctrl.markChanged(prompt: v),
                  ),
                  if (_prompt.text.trim().isEmpty && !_ctrl.recorder.visible)
                    _promptGuide(palette, s),
                  const SizedBox(height: 10),
                  _attachment(s),
                  if (message != null)
                    Padding(
                      padding: const EdgeInsets.only(top: 10),
                      child: Wrap(
                        spacing: 8,
                        runSpacing: 4,
                        crossAxisAlignment: WrapCrossAlignment.center,
                        children: [
                          Text(
                            message,
                            style: TextStyle(fontSize: 13, color: errorColor),
                          ),
                          if (showOpenSettings)
                            TextButton(
                              key: const Key('record_open_settings'),
                              onPressed: widget.api.openAppSettings,
                              style: TextButton.styleFrom(
                                padding: EdgeInsets.zero,
                                minimumSize: const Size(0, 28),
                                foregroundColor: palette.iconMuted,
                                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                              ),
                              child: Text(
                                '${s.openSettingsAction} ›',
                                style: const TextStyle(
                                  fontSize: 13,
                                  decoration: TextDecoration.none,
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                  _previewFooter(s, palette),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
