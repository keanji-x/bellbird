import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import 'lyrics_notebook.dart';

class LyricStationeryResult {
  const LyricStationeryResult({
    required this.title,
    required this.rawLyrics,
    required this.saveAndSing,
    this.existingDraftId,
  });

  final String title;
  final String rawLyrics;
  final bool saveAndSing;
  final String? existingDraftId;
}

enum _LyricCloseChoice { saveDraft, discard }

/// Guided bracket-free songwriting drawer (`写一首歌`), pre-seeding
/// `01 · 主歌` + `02 · 副歌` when empty and offering a clean 2-option
/// confirmation (`存为草稿` vs `删除`) when closing with non-empty lyrics.
///
/// Swipe-down and barrier dismissal are disabled (`enableDrag: false`,
/// `isDismissible: false`) so typed lyrics can never be silently dropped.
Future<LyricStationeryResult?> showLyricStationerySheet({
  required BuildContext context,
  required MorandiPalette palette,
  required String initialTitle,
  required String initialRawLyrics,
  String? existingDraftId,
  String? liveAudioHint,
  Listenable? liveAudioListenable,
  String? Function(BuildContext context)? liveAudioHintBuilder,
  String? Function(String rawLyrics)? estimateDurationLabel,
  bool Function(String rawLyrics)? isDurationOverCapacity,
  Future<bool> Function(LyricStationeryResult result)? onSaveDraft,
  Future<bool> Function(String draftId)? onDeleteDraft,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<LyricStationeryResult>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    enableDrag: false,
    isDismissible: false,
    builder: (ctx) {
      final sheet = _LyricStationeryContent(
        palette: palette,
        initialTitle: initialTitle,
        initialRawLyrics: initialRawLyrics,
        existingDraftId: existingDraftId,
        liveAudioHint: liveAudioHint,
        liveAudioListenable: liveAudioListenable,
        liveAudioHintBuilder: liveAudioHintBuilder,
        estimateDurationLabel: estimateDurationLabel,
        isDurationOverCapacity: isDurationOverCapacity,
        onSaveDraft: onSaveDraft,
        onDeleteDraft: onDeleteDraft,
        languageController: languageController,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _EditableBlock {
  _EditableBlock({required this.kind, required String text})
    : controller = TextEditingController(text: text);
  LyricSectionKind kind;
  final TextEditingController controller;
  void dispose() => controller.dispose();
}

final RegExp _tagTokenRe = RegExp(
  r'\[(verse|chorus|bridge|outro|instrumental)\]',
  caseSensitive: false,
);
final RegExp _paragraphSplitRe = RegExp(r'\n\s*\n+');

class _LyricStationeryContent extends StatefulWidget {
  const _LyricStationeryContent({
    required this.palette,
    required this.initialTitle,
    required this.initialRawLyrics,
    this.existingDraftId,
    this.liveAudioHint,
    this.liveAudioListenable,
    this.liveAudioHintBuilder,
    this.estimateDurationLabel,
    this.isDurationOverCapacity,
    this.onSaveDraft,
    this.onDeleteDraft,
    this.languageController,
  });

  final MorandiPalette palette;
  final String initialTitle;
  final String initialRawLyrics;
  final String? existingDraftId;
  final String? liveAudioHint;
  final Listenable? liveAudioListenable;
  final String? Function(BuildContext context)? liveAudioHintBuilder;
  final String? Function(String rawLyrics)? estimateDurationLabel;
  final bool Function(String rawLyrics)? isDurationOverCapacity;
  final Future<bool> Function(LyricStationeryResult result)? onSaveDraft;
  final Future<bool> Function(String draftId)? onDeleteDraft;
  final AppLanguageController? languageController;

  @override
  State<_LyricStationeryContent> createState() =>
      _LyricStationeryContentState();
}

class _LyricStationeryContentState extends State<_LyricStationeryContent> {
  late final TextEditingController _titleCtrl;
  late final List<_EditableBlock> _blocks;
  int? _openMenuIndex;
  bool _popped = false;
  bool _saving = false;
  bool _confirmingClose = false;
  bool _hasLyrics = false;
  String? _saveError;

  @override
  void initState() {
    super.initState();
    _titleCtrl = TextEditingController(text: widget.initialTitle);
    if (widget.initialRawLyrics.trim().isEmpty) {
      _blocks = [
        _EditableBlock(kind: LyricSectionKind.verse, text: ''),
        _EditableBlock(kind: LyricSectionKind.chorus, text: ''),
      ];
    } else {
      final parsed = parseLyricsToBlocks(widget.initialRawLyrics);
      _blocks = parsed.isEmpty
          ? [
              _EditableBlock(kind: LyricSectionKind.verse, text: ''),
              _EditableBlock(kind: LyricSectionKind.chorus, text: ''),
            ]
          : [
              for (final b in parsed) _EditableBlock(kind: b.kind, text: b.text),
            ];
    }
    _hasLyrics = _computeHasSingableLyrics();
  }

  @override
  void dispose() {
    _titleCtrl.dispose();
    for (final b in _blocks) {
      b.dispose();
    }
    super.dispose();
  }

  String _compiledLyrics() => compileBlocksToLyrics([
    for (final b in _blocks) LyricBlock(kind: b.kind, text: b.controller.text),
  ]);

  bool _computeHasSingableLyrics() =>
      stripLyricStructureTags(_compiledLyrics()).trim().isNotEmpty;

  LyricStationeryResult _buildResult(
    String compiled, {
    required bool saveAndSing,
  }) {
    final firstLine = compiled
        .split('\n')
        .firstWhere(
          (l) => l.trim().isNotEmpty && !l.trim().startsWith('['),
          orElse: () => 'Untitled',
        )
        .trim();
    final rawTitle = _titleCtrl.text.trim();
    final title = rawTitle.isNotEmpty
        ? rawTitle
        : (firstLine.length > 16 ? firstLine.substring(0, 16) : firstLine);
    return LyricStationeryResult(
      title: title,
      rawLyrics: compiled,
      saveAndSing: saveAndSing,
      existingDraftId: widget.existingDraftId,
    );
  }

  void _discardAndClose() {
    if (_popped || _saving) return;
    _popped = true;
    Navigator.of(context).pop();
  }

  Future<void> _requestClose() async {
    if (_popped || _saving || _confirmingClose) return;
    final compiled = _compiledLyrics();
    if (compiled.isEmpty) {
      _popped = true;
      if (widget.initialRawLyrics.trim().isNotEmpty) {
        Navigator.of(context).pop(
          const LyricStationeryResult(
            title: '',
            rawLyrics: '',
            saveAndSing: false,
            existingDraftId: null,
          ),
        );
      } else {
        Navigator.of(context).pop();
      }
      return;
    }

    FocusScope.of(context).unfocus();
    setState(() {
      _confirmingClose = true;
      _openMenuIndex = null;
    });
    _LyricCloseChoice? choice;
    try {
      final pal = widget.palette;
      final lang = widget.languageController;
      choice = await showModalBottomSheet<_LyricCloseChoice>(
        context: context,
        backgroundColor: Colors.transparent,
        isScrollControlled: true,
        useSafeArea: true,
        builder: (confirmCtx) {
          final cs = AppStrings.of(confirmCtx);
          final confirmSheet = BraunSheetScaffold(
            key: const Key('lyric_close_confirm_sheet'),
            palette: pal,
            title: cs.radioLyricCloseDialogTitle,
            primaryButtonLabel: cs.radioLyricSaveAsDraft,
            primaryButtonKey: const Key('lyric_close_save_draft_btn'),
            onPrimaryPressed: () =>
                Navigator.of(confirmCtx).pop(_LyricCloseChoice.saveDraft),
            secondaryLinkLabel: cs.radioLyricDiscardAction,
            secondaryLinkKey: const Key('lyric_close_discard_btn'),
            onSecondaryLink: () =>
                Navigator.of(confirmCtx).pop(_LyricCloseChoice.discard),
            child: Material(
              type: MaterialType.transparency,
              child: Text(
                cs.radioLyricCloseDialogHint,
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 13.5,
                  height: 1.45,
                ),
              ),
            ),
          );
          return lang == null
              ? confirmSheet
              : AppLanguageScope(controller: lang, child: confirmSheet);
        },
      );
    } finally {
      if (mounted) {
        setState(() => _confirmingClose = false);
      } else {
        _confirmingClose = false;
      }
    }

    if (!mounted || choice == null) return;
    if (choice == _LyricCloseChoice.saveDraft) {
      await _finish(saveAndSing: false);
      return;
    }

    final existingId = widget.existingDraftId;
    final deleteCb = widget.onDeleteDraft;
    if (existingId != null && deleteCb != null) {
      setState(() {
        _saving = true;
        _saveError = null;
      });
      var ok = false;
      try {
        ok = await deleteCb(existingId);
      } catch (_) {
        ok = false;
      }
      if (!mounted) return;
      if (!ok) {
        setState(() {
          _saving = false;
          _saveError = AppStrings.of(context).radioStudioSaveFailed;
        });
        return;
      }
      _popped = true;
      HapticFeedback.lightImpact();
      Navigator.of(context).pop();
      return;
    }

    _discardAndClose();
  }

  Future<void> _finish({required bool saveAndSing}) async {
    if (_popped || _saving) return;
    final compiled = _compiledLyrics();
    final hasSingable = stripLyricStructureTags(compiled).trim().isNotEmpty;
    if (saveAndSing && !hasSingable) return;
    if (compiled.isEmpty) {
      _popped = true;
      if (widget.initialRawLyrics.trim().isNotEmpty) {
        Navigator.of(context).pop(
          const LyricStationeryResult(
            title: '',
            rawLyrics: '',
            saveAndSing: false,
            existingDraftId: null,
          ),
        );
      } else {
        Navigator.of(context).pop();
      }
      return;
    }

    final result = _buildResult(compiled, saveAndSing: saveAndSing);
    final saveCb = widget.onSaveDraft;
    if (saveCb != null) {
      FocusScope.of(context).unfocus();
      setState(() {
        _saving = true;
        _openMenuIndex = null;
        _saveError = null;
      });
      var ok = false;
      try {
        ok = await saveCb(result);
      } catch (_) {
        ok = false;
      }
      if (!mounted) return;
      if (!ok) {
        setState(() {
          _saving = false;
          _saveError = AppStrings.of(context).radioStudioSaveFailed;
        });
        return;
      }
    }

    _popped = true;
    HapticFeedback.lightImpact();
    Navigator.of(context).pop(result);
  }

  void _appendSection(LyricSectionKind kind) {
    if (_saving) return;
    HapticFeedback.selectionClick();
    setState(() {
      _blocks.add(_EditableBlock(kind: kind, text: ''));
      _openMenuIndex = null;
    });
  }

  void _handleTextChanged(int index, String value) {
    if (_saving) return;
    final normalized = value.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    final hasTags = _tagTokenRe.hasMatch(normalized);
    final hasBlankSplit = _paragraphSplitRe.hasMatch(normalized);
    if (!hasTags && !hasBlankSplit) {
      final nowHasLyrics = _computeHasSingableLyrics();
      if (nowHasLyrics != _hasLyrics ||
          widget.estimateDurationLabel != null ||
          _saveError != null) {
        setState(() {
          _hasLyrics = nowHasLyrics;
        });
      }
      return;
    }

    final trimmedTagOnly = RegExp(
      r'^\s*\[(verse|chorus|bridge|outro|instrumental)\]\s*$',
      caseSensitive: false,
    ).firstMatch(normalized);
    if (trimmedTagOnly != null) {
      final kind = LyricSectionKind.fromTag(trimmedTagOnly.group(1)!)!;
      setState(() {
        _blocks[index].kind = kind;
        _blocks[index].controller.clear();
        _openMenuIndex = null;
        _hasLyrics = _computeHasSingableLyrics();
      });
      return;
    }

    final parsed = hasTags
        ? parseLyricsToBlocks(normalized)
        : normalized
              .split(_paragraphSplitRe)
              .map((p) => p.trim())
              .where((p) => p.isNotEmpty)
              .map((p) => LyricBlock(kind: _blocks[index].kind, text: p))
              .toList(growable: false);
    if (parsed.isEmpty && !normalized.endsWith('\n\n')) {
      final stripped = normalized.replaceAll(_tagTokenRe, '').trim();
      setState(() {
        _blocks[index].controller.text = stripped;
        _openMenuIndex = null;
        _hasLyrics = _computeHasSingableLyrics();
      });
      return;
    }

    setState(() {
      final old = _blocks.removeAt(index);
      old.dispose();
      final replacements = [
        for (var i = 0; i < parsed.length; i++)
          _EditableBlock(
            kind: i == 0 && !hasTags ? old.kind : parsed[i].kind,
            text: parsed[i].text,
          ),
      ];
      if (normalized.endsWith('\n\n')) {
        replacements.add(
          _EditableBlock(kind: LyricSectionKind.verse, text: ''),
        );
      }
      _blocks.insertAll(index, replacements);
      _openMenuIndex = null;
      _hasLyrics = _computeHasSingableLyrics();
    });
  }

  String _kindLabel(AppStrings s, LyricSectionKind k) => switch (k) {
    LyricSectionKind.verse => s.radioSectionVerse,
    LyricSectionKind.chorus => s.radioSectionChorus,
    LyricSectionKind.bridge => s.radioSectionBridge,
    LyricSectionKind.outro => s.radioSectionOutro,
    LyricSectionKind.instrumental => s.radioSectionInterlude,
  };

  String _hintForKind(AppStrings s, LyricSectionKind k) => switch (k) {
    LyricSectionKind.verse => s.radioGuideVerseHint,
    LyricSectionKind.chorus => s.radioGuideChorusHint,
    _ => s.radioStationeryPlaceholder,
  };

  void _removeAt(int i) {
    if (_saving) return;
    if (_blocks.length <= 1) {
      _blocks[0].controller.clear();
      setState(() {
        _blocks[0].kind = LyricSectionKind.verse;
        _openMenuIndex = null;
        _hasLyrics = _computeHasSingableLyrics();
      });
      return;
    }
    HapticFeedback.selectionClick();
    _blocks.removeAt(i).dispose();
    setState(() {
      _openMenuIndex = null;
      _hasLyrics = _computeHasSingableLyrics();
    });
  }

  Widget _buildLiveAudioHintRow(MorandiPalette pal, String audioHint) {
    if (audioHint.isEmpty) return const SizedBox.shrink();
    return Padding(
      key: const Key('lyric_live_audio_hint'),
      padding: const EdgeInsets.only(bottom: 10),
      child: Row(
        children: [
          Container(
            width: 6,
            height: 6,
            decoration: BoxDecoration(
              color: pal.success,
              shape: BoxShape.circle,
            ),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              audioHint,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.inkSecondary,
                fontSize: 12,
                fontWeight: FontWeight.w500,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final compiled = _compiledLyrics();
    final durationLabel =
        widget.estimateDurationLabel?.call(compiled)?.trim() ?? '';
    final isOverCapacity =
        durationLabel.isNotEmpty &&
        (widget.isDurationOverCapacity?.call(compiled) ?? false);
    final liveAudioListenable = widget.liveAudioListenable;
    final liveAudioHintBuilder = widget.liveAudioHintBuilder;
    var vocalSectionIndex = 0;

    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop) {
          _requestClose();
        }
      },
      child: Padding(
        padding: EdgeInsets.only(
          bottom: MediaQuery.of(context).viewInsets.bottom,
        ),
        child: BraunSheetScaffold(
          key: const Key('lyric_stationery_sheet'),
          palette: pal,
          title: s.radioWriteSongTitle,
          onClose: _requestClose,
          primaryButtonLabel: s.radioStartSingingAction,
          primaryButtonKey: const Key('lyric_stationery_sing_btn'),
          primaryEnabled: _hasLyrics && !_saving && !_confirmingClose,
          primaryBusy: _saving,
          onPrimaryPressed: (_hasLyrics && !_saving && !_confirmingClose)
              ? () => _finish(saveAndSing: true)
              : null,
          child: Material(
            type: MaterialType.transparency,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (_saveError != null) ...[
                  Padding(
                    padding: const EdgeInsets.only(bottom: 10),
                    child: Wrap(
                      alignment: WrapAlignment.spaceBetween,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      spacing: 12,
                      runSpacing: 4,
                      children: [
                        Text(
                          _saveError!,
                          key: const Key('lyric_save_error'),
                          style: TextStyle(
                            color: pal.danger,
                            fontSize: 12.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                        Semantics(
                          button: true,
                          label: s.discardAction,
                          child: InkWell(
                            key: const Key('lyric_discard_btn'),
                            borderRadius: BorderRadius.circular(6),
                            onTap: _saving ? null : _discardAndClose,
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 4,
                                vertical: 2,
                              ),
                              child: Text(
                                '${s.discardAction} ›',
                                style: TextStyle(
                                  color: pal.iconMuted,
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w500,
                                  decoration: TextDecoration.none,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
                if (liveAudioListenable != null && liveAudioHintBuilder != null)
                  ListenableBuilder(
                    listenable: liveAudioListenable,
                    builder: (ctx, _) => _buildLiveAudioHintRow(
                      pal,
                      liveAudioHintBuilder(ctx)?.trim() ?? '',
                    ),
                  )
                else
                  _buildLiveAudioHintRow(
                    pal,
                    widget.liveAudioHint?.trim() ?? '',
                  ),
                ExcludeFocus(
                  excluding: _saving || _confirmingClose,
                  child: AbsorbPointer(
                    absorbing: _saving || _confirmingClose,
                    child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      BraunEtchedField(
                        palette: pal,
                        fieldKey: const Key('stationery_title_field'),
                        controller: _titleCtrl,
                        readOnly: _saving || _confirmingClose,
                        maxLength: 32,
                        hintText: s.radioStationeryTitleHint,
                      ),
                      const SizedBox(height: 14),
                      for (var i = 0; i < _blocks.length; i++) ...[
                        if (_blocks[i].kind == LyricSectionKind.instrumental)
                          _InterludeRow(
                            key: Key('stationery_interlude_$i'),
                            palette: pal,
                            label: s.radioSectionInterlude,
                            onRemove: () => _removeAt(i),
                          )
                        else
                          () {
                            vocalSectionIndex++;
                            final numStr = vocalSectionIndex
                                .toString()
                                .padLeft(2, '0');
                            final kindLabel = _kindLabel(s, _blocks[i].kind);
                            return _StanzaRow(
                              index: i,
                              palette: pal,
                              block: _blocks[i],
                              headerLabel: '$numStr · $kindLabel',
                              hintText: _hintForKind(s, _blocks[i].kind),
                              readOnly: _saving || _confirmingClose,
                              menuOpen: _openMenuIndex == i,
                              onToggleMenu: () {
                                if (_saving) return;
                                setState(
                                  () => _openMenuIndex =
                                      _openMenuIndex == i ? null : i,
                                );
                              },
                              onChanged: (v) => _handleTextChanged(i, v),
                              onSelectKind: (k) {
                                if (_saving) return;
                                HapticFeedback.selectionClick();
                                setState(() {
                                  _blocks[i].kind = k;
                                  _openMenuIndex = null;
                                  _hasLyrics = _computeHasSingableLyrics();
                                });
                              },
                              onAddInterlude: () {
                                if (_saving) return;
                                HapticFeedback.selectionClick();
                                setState(() {
                                  _blocks.insert(
                                    i + 1,
                                    _EditableBlock(
                                      kind: LyricSectionKind.instrumental,
                                      text: '',
                                    ),
                                  );
                                  if (i + 2 >= _blocks.length) {
                                    _blocks.add(
                                      _EditableBlock(
                                        kind: LyricSectionKind.verse,
                                        text: '',
                                      ),
                                    );
                                  }
                                  _openMenuIndex = null;
                                  _hasLyrics = _computeHasSingableLyrics();
                                });
                              },
                              onRemove: _blocks.length > 1
                                  ? () {
                                      if (_saving) return;
                                      _removeAt(i);
                                    }
                                  : null,
                            );
                          }(),
                        const SizedBox(height: 12),
                      ],
                      Container(
                        padding: const EdgeInsets.only(top: 6),
                        decoration: BoxDecoration(
                          border: Border(
                            top: BorderSide(color: pal.hairline, width: 0.8),
                          ),
                        ),
                        child: Wrap(
                          alignment: WrapAlignment.spaceBetween,
                          crossAxisAlignment: WrapCrossAlignment.center,
                          spacing: 12,
                          runSpacing: 4,
                          children: [
                            Wrap(
                              spacing: 14,
                              runSpacing: 4,
                              crossAxisAlignment: WrapCrossAlignment.center,
                              children: [
                                _SectionActionLink(
                                  key: const Key('lyric_add_verse_btn'),
                                  palette: pal,
                                  label: s.radioAddVerseAction,
                                  onTap: () =>
                                      _appendSection(LyricSectionKind.verse),
                                ),
                                _SectionActionLink(
                                  key: const Key('lyric_add_chorus_btn'),
                                  palette: pal,
                                  label: s.radioAddChorusAction,
                                  onTap: () =>
                                      _appendSection(LyricSectionKind.chorus),
                                ),
                              ],
                            ),
                            if (durationLabel.isNotEmpty)
                              Padding(
                                padding: const EdgeInsets.symmetric(
                                  vertical: 8,
                                ),
                                child: Text(
                                  durationLabel,
                                  key: const Key('lyric_duration_estimate'),
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    color: isOverCapacity
                                        ? pal.warning
                                        : pal.iconMuted,
                                    fontSize: 12,
                                    fontWeight: FontWeight.w500,
                                    fontFeatures: const [
                                      FontFeature.tabularFigures(),
                                    ],
                                  ),
                                ),
                              ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
                ),
                const SizedBox(height: 4),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _SectionActionLink extends StatelessWidget {
  const _SectionActionLink({
    super.key,
    required this.palette,
    required this.label,
    required this.onTap,
  });

  final MorandiPalette palette;
  final String label;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: label,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(6),
        splashColor: palette.ink.withValues(alpha: 0.08),
        highlightColor: palette.ink.withValues(alpha: 0.05),
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 40),
          child: Center(
            widthFactor: 1.0,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 2, vertical: 6),
              child: Text(
                label,
                maxLines: 1,
                softWrap: false,
                style: TextStyle(
                  color: palette.inkSecondary,
                  fontSize: 13,
                  fontWeight: FontWeight.w500,
                  decoration: TextDecoration.none,
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _StanzaRow extends StatelessWidget {
  const _StanzaRow({
    required this.index,
    required this.palette,
    required this.block,
    required this.headerLabel,
    required this.hintText,
    required this.readOnly,
    required this.menuOpen,
    required this.onToggleMenu,
    required this.onChanged,
    required this.onSelectKind,
    required this.onAddInterlude,
    this.onRemove,
  });

  final int index;
  final MorandiPalette palette;
  final _EditableBlock block;
  final String headerLabel;
  final String hintText;
  final bool readOnly;
  final bool menuOpen;
  final VoidCallback onToggleMenu;
  final ValueChanged<String> onChanged;
  final ValueChanged<LyricSectionKind> onSelectKind;
  final VoidCallback onAddInterlude;
  final VoidCallback? onRemove;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final accent = palette.accent;
    final isHighlighted = block.kind != LyricSectionKind.verse;

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (menuOpen) ...[
          Container(
            key: Key('stationery_popover_$index'),
            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
            decoration: BoxDecoration(
              color: palette.sheetBackground,
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: palette.hairline, width: 0.8),
            ),
            child: Wrap(
              spacing: 2,
              runSpacing: 2,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                for (final (kind, label) in [
                  (LyricSectionKind.verse, s.radioSectionVerse),
                  (LyricSectionKind.chorus, s.radioSectionChorus),
                  (LyricSectionKind.bridge, s.radioSectionBridge),
                  (LyricSectionKind.outro, s.radioSectionOutro),
                ])
                  InkWell(
                    key: Key('stationery_pick_${kind.wireTag}'),
                    borderRadius: BorderRadius.circular(7),
                    onTap: readOnly ? null : () => onSelectKind(kind),
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 7,
                      ),
                      decoration: BoxDecoration(
                        color: block.kind == kind
                            ? palette.ink.withValues(alpha: 0.13)
                            : Colors.transparent,
                        borderRadius: BorderRadius.circular(7),
                      ),
                      child: Text(
                        label,
                        style: TextStyle(
                          color: block.kind == kind
                              ? palette.ink
                              : palette.iconMuted,
                          fontSize: 12.5,
                          fontWeight: block.kind == kind
                              ? FontWeight.w600
                              : FontWeight.w400,
                        ),
                      ),
                    ),
                  ),
                InkWell(
                  key: const Key('stationery_add_interlude'),
                  borderRadius: BorderRadius.circular(7),
                  onTap: readOnly ? null : onAddInterlude,
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 7,
                    ),
                    child: Text(
                      '+ ${s.radioAddInterlude}',
                      style: TextStyle(
                        color: palette.iconMuted,
                        fontSize: 12.5,
                      ),
                    ),
                  ),
                ),
                if (onRemove != null)
                  IconButton(
                    key: const Key('stationery_remove_block'),
                    tooltip: s.radioRemoveBlock,
                    onPressed: readOnly ? null : onRemove,
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: 32,
                      height: 32,
                    ),
                    icon: Icon(
                      Icons.close_rounded,
                      size: 16,
                      color: palette.iconMuted,
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(height: 6),
        ],
        IntrinsicHeight(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              GestureDetector(
                key: Key('stationery_margin_$index'),
                behavior: HitTestBehavior.opaque,
                onTap: onToggleMenu,
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(4, 2, 12, 2),
                  child: SizedBox(
                    width: 2.2,
                    child: CustomPaint(
                      painter: _SectionLinePainter(
                        palette: palette,
                        kind: block.kind,
                      ),
                    ),
                  ),
                ),
              ),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    GestureDetector(
                      behavior: HitTestBehavior.opaque,
                      onTap: onToggleMenu,
                      child: Padding(
                        padding: const EdgeInsets.only(bottom: 2),
                        child: Text(
                          headerLabel,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: isHighlighted ? accent : palette.iconMuted,
                            fontSize: 11.5,
                            fontWeight: FontWeight.w600,
                            letterSpacing: 0.4,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      ),
                    ),
                    TextField(
                      key: Key('stationery_block_field_$index'),
                      controller: block.controller,
                      readOnly: readOnly,
                      onChanged: onChanged,
                      maxLines: null,
                      minLines: 2,
                      cursorColor: accent,
                      style: TextStyle(
                        color: palette.ink,
                        fontSize: 15,
                        height: 1.6,
                      ),
                      decoration: InputDecoration(
                        border: InputBorder.none,
                        isDense: true,
                        contentPadding: const EdgeInsets.symmetric(vertical: 4),
                        hintText: hintText,
                        hintStyle: TextStyle(
                          color: palette.iconMuted,
                          fontSize: 14,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _SectionLinePainter extends CustomPainter {
  const _SectionLinePainter({required this.palette, required this.kind});
  final MorandiPalette palette;
  final LyricSectionKind kind;

  @override
  void paint(Canvas canvas, Size size) {
    final x = size.width / 2;
    final p = Paint()..strokeCap = StrokeCap.round;
    final accent = palette.accent;
    switch (kind) {
      case LyricSectionKind.verse:
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          p
            ..color = palette.ink.withValues(alpha: 0.24)
            ..strokeWidth = 1.4,
        );
      case LyricSectionKind.chorus:
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          p
            ..color = accent
            ..strokeWidth = 2.0,
        );
      case LyricSectionKind.bridge:
        p
          ..color = accent.withValues(alpha: 0.92)
          ..strokeWidth = 1.8;
        for (var y = 0.0; y < size.height; y += 11) {
          canvas.drawLine(
            Offset(x, y),
            Offset(x, (y + 6).clamp(0.0, size.height)),
            p,
          );
        }
      case LyricSectionKind.outro:
        p
          ..shader = LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [accent, accent.withValues(alpha: 0.08)],
          ).createShader(Rect.fromLTWH(x - 1, 0, 2, size.height))
          ..strokeWidth = 1.8;
        canvas.drawLine(Offset(x, 0), Offset(x, size.height), p);
      case LyricSectionKind.instrumental:
        break;
    }
  }

  @override
  bool shouldRepaint(_SectionLinePainter old) =>
      old.kind != kind || old.palette != palette;
}

class _InterludeRow extends StatelessWidget {
  const _InterludeRow({
    super.key,
    required this.palette,
    required this.label,
    required this.onRemove,
  });

  final MorandiPalette palette;
  final String label;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    final dots = Expanded(
      child: CustomPaint(
        size: const Size(double.infinity, 2),
        painter: _DotsPainter(color: palette.accent.withValues(alpha: 0.35)),
      ),
    );
    return InkWell(
      onTap: onRemove,
      borderRadius: BorderRadius.circular(8),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 16),
        child: Row(
          children: [
            dots,
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              child: Text(
                label,
                style: TextStyle(
                  color: palette.iconMuted,
                  fontSize: 11.5,
                  letterSpacing: 1.2,
                ),
              ),
            ),
            dots,
          ],
        ),
      ),
    );
  }
}

class _DotsPainter extends CustomPainter {
  const _DotsPainter({required this.color});
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()..color = color;
    for (var x = 0.0; x < size.width; x += 5) {
      canvas.drawCircle(Offset(x, size.height / 2), 0.9, p);
    }
  }

  @override
  bool shouldRepaint(_DotsPainter old) => old.color != color;
}
