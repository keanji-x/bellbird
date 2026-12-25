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

/// Opens the standalone fullscreen Braun lyric editor page (`写一首歌`),
/// eliminating stacked modal bottom sheets while keeping a single-layer
/// save-draft/delete confirmation sheet when closing with non-empty lyrics.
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
  return Navigator.of(context).push<LyricStationeryResult>(
    MaterialPageRoute<LyricStationeryResult>(
      builder: (ctx) {
        final page = _LyricStationeryContent(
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
            ? page
            : AppLanguageScope(controller: languageController, child: page);
      },
    ),
  );
}

class _EditableBlock {
  _EditableBlock({required this.kind, required String text})
    : controller = TextEditingController(text: text),
      focusNode = kind.isVocal ? FocusNode() : null,
      itemKey = GlobalKey();
  LyricSectionKind kind;
  final TextEditingController controller;
  final FocusNode? focusNode;
  final GlobalKey itemKey;
  void dispose() {
    controller.dispose();
    focusNode?.dispose();
  }
}

final RegExp _tagTokenRe = RegExp(
  r'\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]',
  caseSensitive: false,
);
final RegExp _standaloneTagLineRe = RegExp(
  r'^\s*\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]\s*$',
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
  late final ScrollController _scrollCtrl;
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
    _scrollCtrl = ScrollController();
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
    _scrollCtrl.dispose();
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

  void _focusBlockAfterFrame(
    _EditableBlock block, {
    int? cursorOffset,
    bool moveCursorToEnd = false,
  }) {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_blocks.contains(block)) return;
      final targetCtx = block.itemKey.currentContext;
      if (targetCtx != null) {
        Scrollable.ensureVisible(
          targetCtx,
          alignment: 0.9,
          duration: Duration.zero,
        );
      } else if (_scrollCtrl.hasClients) {
        _scrollCtrl.jumpTo(_scrollCtrl.position.maxScrollExtent);
      }
      final node = block.focusNode;
      if (node != null && node.canRequestFocus) {
        node.requestFocus();
        if (cursorOffset != null) {
          block.controller.selection = TextSelection.collapsed(
            offset: cursorOffset.clamp(0, block.controller.text.length),
          );
        } else if (moveCursorToEnd) {
          block.controller.selection = TextSelection.collapsed(
            offset: block.controller.text.length,
          );
        }
      }
    });
  }

  void _appendSection(LyricSectionKind kind) {
    if (_saving || _confirmingClose) return;
    HapticFeedback.selectionClick();
    final newBlock = _EditableBlock(kind: kind, text: '');
    setState(() {
      _blocks.add(newBlock);
      _openMenuIndex = null;
    });
    _focusBlockAfterFrame(newBlock);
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

    final trimmedTagOnly = _standaloneTagLineRe.firstMatch(normalized);
    if (trimmedTagOnly != null) {
      final kind = LyricSectionKind.fromTag(trimmedTagOnly.group(1)!)!;
      final old = _blocks[index];
      if (kind.isVocal != old.kind.isVocal) {
        setState(() {
          _blocks[index] = _EditableBlock(kind: kind, text: '');
          _openMenuIndex = null;
          _hasLyrics = _computeHasSingableLyrics();
        });
        old.dispose();
      } else {
        setState(() {
          old.kind = kind;
          old.controller.clear();
          _openMenuIndex = null;
          _hasLyrics = _computeHasSingableLyrics();
        });
      }
      return;
    }

    final plainSegments = <({String text, int start, int end})>[];
    if (!hasTags) {
      var searchFrom = 0;
      for (final m in _paragraphSplitRe.allMatches(normalized)) {
        _addTrimmedSegment(plainSegments, normalized, searchFrom, m.start);
        searchFrom = m.end;
      }
      _addTrimmedSegment(
        plainSegments,
        normalized,
        searchFrom,
        normalized.length,
      );
    }

    final parsed = hasTags
        ? parseLyricsToBlocks(normalized)
        : [
            for (final seg in plainSegments)
              LyricBlock(kind: _blocks[index].kind, text: seg.text),
          ];
    if (parsed.isEmpty && !normalized.endsWith('\n\n')) {
      final stripped = normalized.replaceAll(_tagTokenRe, '').trim();
      setState(() {
        _blocks[index].controller.text = stripped;
        _openMenuIndex = null;
        _hasLyrics = _computeHasSingableLyrics();
      });
      return;
    }

    final oldBlock = _blocks[index];
    final hadFocus = oldBlock.focusNode?.hasFocus ?? false;
    final rawText = oldBlock.controller.text;
    final rawSel = oldBlock.controller.selection;
    final rawCursor = rawSel.isValid
        ? rawSel.extentOffset.clamp(0, rawText.length)
        : rawText.length;
    final normalizedCursor = rawText
        .substring(0, rawCursor)
        .replaceAll('\r\n', '\n')
        .replaceAll('\r', '\n')
        .length
        .clamp(0, normalized.length);
    final trailingDoubleEnter = normalized.endsWith('\n\n');
    final trailingSplitStart = trailingDoubleEnter
        ? (_paragraphSplitRe.allMatches(normalized).lastOrNull?.start ??
              normalized.length)
        : normalized.length + 1;

    _EditableBlock? focusTarget;
    int? targetCursorOffset;
    setState(() {
      final old = _blocks.removeAt(index);
      final replacements = [
        for (var i = 0; i < parsed.length; i++)
          _EditableBlock(
            kind: i == 0 && !hasTags ? old.kind : parsed[i].kind,
            text: parsed[i].text,
          ),
      ];
      if (trailingDoubleEnter) {
        replacements.add(
          _EditableBlock(kind: LyricSectionKind.verse, text: ''),
        );
      }
      _blocks.insertAll(index, replacements);
      _openMenuIndex = null;
      _hasLyrics = _computeHasSingableLyrics();
      if (hadFocus && replacements.isNotEmpty) {
        if (!hasTags) {
          if (trailingDoubleEnter && normalizedCursor >= trailingSplitStart) {
            focusTarget = replacements.last;
            targetCursorOffset = 0;
          } else {
            for (var i = 0; i < plainSegments.length; i++) {
              final seg = plainSegments[i];
              if (normalizedCursor <= seg.end) {
                focusTarget = replacements[i];
                targetCursorOffset = (normalizedCursor - seg.start).clamp(
                  0,
                  seg.text.length,
                );
                break;
              }
            }
          }
        }
        if (focusTarget == null) {
          for (final cand in replacements.reversed) {
            if (cand.focusNode != null) {
              focusTarget = cand;
              targetCursorOffset = cand.controller.text.length;
              break;
            }
          }
        }
      }
      old.dispose();
    });
    if (focusTarget != null) {
      _focusBlockAfterFrame(
        focusTarget!,
        cursorOffset: targetCursorOffset,
      );
    }
  }

  static void _addTrimmedSegment(
    List<({String text, int start, int end})> out,
    String src,
    int rawStart,
    int rawEnd,
  ) {
    if (rawStart >= rawEnd) return;
    final slice = src.substring(rawStart, rawEnd);
    final trimmed = slice.trim();
    if (trimmed.isEmpty) return;
    final lead = slice.indexOf(trimmed);
    final start = rawStart + lead;
    out.add((text: trimmed, start: start, end: start + trimmed.length));
  }

  String _kindLabel(AppStrings s, LyricSectionKind k) => switch (k) {
    LyricSectionKind.intro => s.radioSectionIntro,
    LyricSectionKind.verse => s.radioSectionVerse,
    LyricSectionKind.preChorus => s.radioSectionPreChorus,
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
    if (_saving || _confirmingClose) return;
    if (_blocks.length <= 1) {
      HapticFeedback.selectionClick();
      final old = _blocks[0];
      setState(() {
        _blocks[0] = _EditableBlock(kind: LyricSectionKind.verse, text: '');
        _openMenuIndex = null;
        _hasLyrics = _computeHasSingableLyrics();
      });
      old.dispose();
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
      padding: const EdgeInsets.only(bottom: 12),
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

  Widget _buildStructureBar(
    AppStrings s,
    MorandiPalette pal, {
    required bool keyboardOpen,
    required bool canSing,
  }) {
    final actions = <(Key, String, LyricSectionKind, bool)>[
      (
        const Key('lyric_add_intro_btn'),
        s.radioAddIntroAction,
        LyricSectionKind.intro,
        false,
      ),
      (
        const Key('lyric_add_verse_btn'),
        s.radioAddVerseAction,
        LyricSectionKind.verse,
        false,
      ),
      (
        const Key('lyric_add_pre_chorus_btn'),
        s.radioAddPreChorusAction,
        LyricSectionKind.preChorus,
        false,
      ),
      (
        const Key('lyric_add_chorus_btn'),
        s.radioAddChorusAction,
        LyricSectionKind.chorus,
        true,
      ),
      (
        const Key('lyric_add_bridge_btn'),
        s.radioAddBridgeAction,
        LyricSectionKind.bridge,
        false,
      ),
      (
        const Key('lyric_add_interlude_btn'),
        s.radioAddInterludeAction,
        LyricSectionKind.instrumental,
        false,
      ),
      (
        const Key('lyric_add_outro_btn'),
        s.radioAddOutroAction,
        LyricSectionKind.outro,
        false,
      ),
    ];

    final strip = SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      padding: EdgeInsets.only(left: 18, right: keyboardOpen ? 10 : 18),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          for (var i = 0; i < actions.length; i++) ...[
            if (i > 0) const SizedBox(width: 14),
            _SectionActionLink(
              key: actions[i].$1,
              palette: pal,
              label: actions[i].$2,
              accented: actions[i].$4,
              onTap: () => _appendSection(actions[i].$3),
            ),
          ],
        ],
      ),
    );

    final singLabel = _saving &&
            !s.radioStartSingingAction.endsWith('…') &&
            !s.radioStartSingingAction.endsWith('...')
        ? '${s.radioStartSingingAction}…'
        : s.radioStartSingingAction;

    return Container(
      decoration: BoxDecoration(
        color: pal.sheetBackground,
        border: Border(
          top: BorderSide(color: pal.hairline, width: 0.8),
        ),
      ),
      child: SafeArea(
        top: false,
        bottom: !keyboardOpen,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            SizedBox(
              height: 46,
              child: Row(
                children: [
                  Expanded(child: strip),
                  if (keyboardOpen)
                    Padding(
                      padding: const EdgeInsets.only(right: 16),
                      child: Semantics(
                        button: true,
                        enabled: canSing,
                        label: s.radioStartSingingAction,
                        child: Material(
                          key: const Key('lyric_stationery_sing_btn'),
                          color: canSing
                              ? pal.ctaFill
                              : pal.ctaFill.withValues(alpha: 0.62),
                          borderRadius: BorderRadius.circular(9),
                          clipBehavior: Clip.antiAlias,
                          child: InkWell(
                            onTap: canSing
                                ? () => _finish(saveAndSing: true)
                                : null,
                            child: ConstrainedBox(
                              constraints: const BoxConstraints(minHeight: 34),
                              child: Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 14,
                                  vertical: 7,
                                ),
                                child: Center(
                                  widthFactor: 1.0,
                                  heightFactor: 1.0,
                                  child: Text(
                                    singLabel,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: canSing
                                          ? pal.ctaInk
                                          : pal.ctaInk.withValues(alpha: 0.92),
                                      fontSize: 13.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),
            if (!keyboardOpen)
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 4, 20, 14),
                child: BraunPrimaryButton(
                  palette: pal,
                  label: s.radioStartSingingAction,
                  buttonKey: const Key('lyric_stationery_sing_btn'),
                  enabled: canSing,
                  busy: _saving,
                  onPressed: canSing ? () => _finish(saveAndSing: true) : null,
                ),
              ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final compiled = _compiledLyrics();
    final rawEstimate =
        widget.estimateDurationLabel?.call(compiled)?.trim() ?? '';
    final durationLabel = rawEstimate.isNotEmpty
        ? rawEstimate
        : s.radioLyricEstimateDuration('0:00');
    final isOverCapacity =
        rawEstimate.isNotEmpty &&
        (widget.isDurationOverCapacity?.call(compiled) ?? false);
    final topDurationText = isOverCapacity && rawEstimate.contains(' · ')
        ? rawEstimate.split(' · ').first.trim()
        : durationLabel;
    final liveAudioListenable = widget.liveAudioListenable;
    final liveAudioHintBuilder = widget.liveAudioHintBuilder;
    final keyboardOpen = MediaQuery.viewInsetsOf(context).bottom > 0;
    final canSing = _hasLyrics && !_saving && !_confirmingClose;
    final overlayStyle = pal.isLight
        ? SystemUiOverlayStyle.dark
        : SystemUiOverlayStyle.light;
    var vocalSectionIndex = 0;

    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop) {
          _requestClose();
        }
      },
      child: AnnotatedRegion<SystemUiOverlayStyle>(
        value: overlayStyle,
        child: Scaffold(
          key: const Key('lyric_stationery_sheet'),
          backgroundColor: pal.sheetBackground,
          resizeToAvoidBottomInset: true,
          body: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Top bar: `←` back + title + live estimated duration flush at 20dp right.
              Container(
                decoration: BoxDecoration(
                  color: pal.sheetBackground,
                  border: Border(
                    bottom: BorderSide(color: pal.hairline, width: 0.8),
                  ),
                ),
                child: SafeArea(
                  bottom: false,
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(6, 4, 20, 4),
                    child: Row(
                      children: [
                        SizedBox(
                          width: 44,
                          height: 44,
                          child: IconButton(
                            key: const Key('lyric_stationery_back_btn'),
                            tooltip: MaterialLocalizations.of(
                              context,
                            ).backButtonTooltip,
                            onPressed: _requestClose,
                            icon: Icon(
                              Icons.arrow_back_rounded,
                              size: 21,
                              color: pal.ink,
                            ),
                          ),
                        ),
                        const SizedBox(width: 2),
                        Expanded(
                          child: Text(
                            s.radioWriteSongTitle,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: pal.ink,
                              fontSize: 17.5,
                              fontWeight: FontWeight.w700,
                              letterSpacing: -0.25,
                            ),
                          ),
                        ),
                        const SizedBox(width: 12),
                        Text(
                          topDurationText,
                          key: isOverCapacity
                              ? const Key('lyric_duration_top_text')
                              : const Key('lyric_duration_estimate'),
                          maxLines: 1,
                          textAlign: TextAlign.end,
                          style: TextStyle(
                            color: isOverCapacity
                                ? pal.warning
                                : pal.iconMuted,
                            fontSize: 12.5,
                            fontWeight: FontWeight.w500,
                            fontFeatures: const [
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              if (isOverCapacity)
                Container(
                  key: const Key('lyric_capacity_warning_banner'),
                  padding: const EdgeInsets.fromLTRB(20, 6, 20, 6),
                  decoration: BoxDecoration(
                    color: pal.sheetBackground,
                    border: Border(
                      bottom: BorderSide(color: pal.hairline, width: 0.8),
                    ),
                  ),
                  child: Text(
                    rawEstimate,
                    key: const Key('lyric_duration_estimate'),
                    softWrap: true,
                    style: TextStyle(
                      color: pal.warning,
                      fontSize: 12,
                      fontWeight: FontWeight.w500,
                      height: 1.35,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
              Expanded(
                child: SingleChildScrollView(
                  controller: _scrollCtrl,
                  keyboardDismissBehavior:
                      ScrollViewKeyboardDismissBehavior.onDrag,
                  padding: const EdgeInsets.fromLTRB(20, 14, 20, 20),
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
                      if (liveAudioListenable != null &&
                          liveAudioHintBuilder != null)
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
                              // Borderless large title input with subtle bottom hairline.
                              Container(
                                key: const Key('stationery_title_field'),
                                decoration: BoxDecoration(
                                  border: Border(
                                    bottom: BorderSide(
                                      color: pal.hairline,
                                      width: 0.8,
                                    ),
                                  ),
                                ),
                                child: TextField(
                                  controller: _titleCtrl,
                                  readOnly: _saving || _confirmingClose,
                                  maxLength: 32,
                                  maxLines: 1,
                                  cursorColor: pal.accent,
                                  style: TextStyle(
                                    color: pal.ink,
                                    fontSize: 18,
                                    fontWeight: FontWeight.w700,
                                    letterSpacing: -0.2,
                                  ),
                                  decoration: InputDecoration(
                                    border: InputBorder.none,
                                    isDense: true,
                                    counterText: '',
                                    contentPadding: const EdgeInsets.only(
                                      top: 2,
                                      bottom: 12,
                                    ),
                                    hintText: s.radioStationeryTitleHint,
                                    hintStyle: TextStyle(
                                      color: pal.iconMuted,
                                      fontSize: 18,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(height: 14),
                              for (var i = 0; i < _blocks.length; i++) ...[
                                if (_blocks[i].kind ==
                                    LyricSectionKind.instrumental)
                                  KeyedSubtree(
                                    key: _blocks[i].itemKey,
                                    child: _InterludeRow(
                                      key: Key('stationery_interlude_$i'),
                                      index: i,
                                      palette: pal,
                                      label: s.radioSectionInterlude,
                                      readOnly: _saving || _confirmingClose,
                                      onRemove: () => _removeAt(i),
                                    ),
                                  )
                                else
                                  () {
                                    vocalSectionIndex++;
                                    final numStr = vocalSectionIndex
                                        .toString()
                                        .padLeft(2, '0');
                                    final kindLabel = _kindLabel(
                                      s,
                                      _blocks[i].kind,
                                    );
                                    return KeyedSubtree(
                                      key: _blocks[i].itemKey,
                                      child: _StanzaRow(
                                        index: i,
                                        palette: pal,
                                        block: _blocks[i],
                                        headerLabel: '$numStr · $kindLabel',
                                        hintText: _hintForKind(
                                          s,
                                          _blocks[i].kind,
                                        ),
                                        readOnly: _saving || _confirmingClose,
                                        menuOpen: _openMenuIndex == i,
                                        onToggleMenu: () {
                                          if (_saving || _confirmingClose) {
                                            return;
                                          }
                                          setState(
                                            () => _openMenuIndex =
                                                _openMenuIndex == i ? null : i,
                                          );
                                        },
                                        onChanged: (v) =>
                                            _handleTextChanged(i, v),
                                        onSelectKind: (k) {
                                          if (_saving || _confirmingClose) {
                                            return;
                                          }
                                          HapticFeedback.selectionClick();
                                          setState(() {
                                            _blocks[i].kind = k;
                                            _openMenuIndex = null;
                                            _hasLyrics =
                                                _computeHasSingableLyrics();
                                          });
                                        },
                                        onRemove: () => _removeAt(i),
                                      ),
                                    );
                                  }(),
                                const SizedBox(height: 12),
                              ],
                            ],
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              ExcludeFocus(
                excluding: _saving || _confirmingClose,
                child: AbsorbPointer(
                  absorbing: _saving || _confirmingClose,
                  child: _buildStructureBar(
                    s,
                    pal,
                    keyboardOpen: keyboardOpen,
                    canSing: canSing,
                  ),
                ),
              ),
            ],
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
    this.accented = false,
  });

  final MorandiPalette palette;
  final String label;
  final VoidCallback onTap;
  final bool accented;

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
          constraints: const BoxConstraints(minHeight: 38),
          child: Center(
            widthFactor: 1.0,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 2, vertical: 6),
              child: Text(
                label,
                maxLines: 1,
                softWrap: false,
                style: TextStyle(
                  color: accented ? palette.accent : palette.inkSecondary,
                  fontSize: 13,
                  fontWeight: accented ? FontWeight.w600 : FontWeight.w500,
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
    required this.onRemove,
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
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final accent = palette.accent;
    final isHighlighted = block.kind != LyricSectionKind.verse;
    final headerColor = isHighlighted ? accent : palette.iconMuted;

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Explicit clickable section header + right-aligned delete `×`.
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Flexible(
              child: InkWell(
                key: Key('stationery_header_$index'),
                borderRadius: BorderRadius.circular(6),
                onTap: readOnly ? null : onToggleMenu,
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 36),
                  child: Padding(
                    padding: const EdgeInsets.only(right: 8),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Flexible(
                          child: Text(
                            headerLabel,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: headerColor,
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              letterSpacing: 0.35,
                              fontFeatures: const [
                                FontFeature.tabularFigures(),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(width: 2),
                        Icon(
                          menuOpen
                              ? Icons.keyboard_arrow_up_rounded
                              : Icons.keyboard_arrow_down_rounded,
                          size: 16,
                          color: headerColor,
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
            SizedBox(
              width: 36,
              height: 36,
              child: IconButton(
                key: Key('stationery_remove_block_$index'),
                tooltip: s.radioRemoveBlock,
                onPressed: readOnly ? null : onRemove,
                padding: EdgeInsets.zero,
                icon: Icon(
                  Icons.close_rounded,
                  size: 16,
                  color: palette.iconMuted,
                ),
              ),
            ),
          ],
        ),
        if (menuOpen) ...[
          const SizedBox(height: 2),
          Container(
            key: Key('stationery_popover_$index'),
            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
            decoration: BoxDecoration(
              color: palette.sheetBackground,
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: palette.hairline, width: 0.8),
            ),
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  for (final (kind, label) in [
                    (LyricSectionKind.intro, s.radioSectionIntro),
                    (LyricSectionKind.verse, s.radioSectionVerse),
                    (LyricSectionKind.preChorus, s.radioSectionPreChorus),
                    (LyricSectionKind.chorus, s.radioSectionChorus),
                    (LyricSectionKind.bridge, s.radioSectionBridge),
                    (LyricSectionKind.outro, s.radioSectionOutro),
                  ])
                    InkWell(
                      key: Key('stationery_pick_${kind.wireTag}'),
                      borderRadius: BorderRadius.circular(6),
                      onTap: readOnly ? null : () => onSelectKind(kind),
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 6,
                        ),
                        decoration: BoxDecoration(
                          color: block.kind == kind
                              ? palette.ink.withValues(alpha: 0.13)
                              : Colors.transparent,
                          borderRadius: BorderRadius.circular(6),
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
                ],
              ),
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
                onTap: readOnly ? null : onToggleMenu,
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
                child: TextField(
                  key: Key('stationery_block_field_$index'),
                  controller: block.controller,
                  focusNode: block.focusNode,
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
                    contentPadding: const EdgeInsets.symmetric(vertical: 2),
                    hintText: hintText,
                    hintStyle: TextStyle(
                      color: palette.iconMuted,
                      fontSize: 14,
                    ),
                  ),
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
      case LyricSectionKind.intro:
        p
          ..shader = LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [accent.withValues(alpha: 0.14), accent.withValues(alpha: 0.78)],
          ).createShader(Rect.fromLTWH(x - 1, 0, 2, size.height))
          ..strokeWidth = 1.6;
        canvas.drawLine(Offset(x, 0), Offset(x, size.height), p);
      case LyricSectionKind.verse:
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          p
            ..color = palette.ink.withValues(alpha: 0.24)
            ..strokeWidth = 1.4,
        );
      case LyricSectionKind.preChorus:
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          p
            ..color = accent.withValues(alpha: 0.72)
            ..strokeWidth = 1.6,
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
    required this.index,
    required this.palette,
    required this.label,
    required this.readOnly,
    required this.onRemove,
  });

  final int index;
  final MorandiPalette palette;
  final String label;
  final bool readOnly;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final dots = Expanded(
      child: CustomPaint(
        size: const Size(double.infinity, 2),
        painter: _DotsPainter(color: palette.accent.withValues(alpha: 0.35)),
      ),
    );
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2),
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
          const SizedBox(width: 4),
          SizedBox(
            width: 36,
            height: 36,
            child: IconButton(
              key: Key('stationery_remove_block_$index'),
              tooltip: s.radioRemoveBlock,
              onPressed: readOnly ? null : onRemove,
              padding: EdgeInsets.zero,
              icon: Icon(
                Icons.close_rounded,
                size: 16,
                color: palette.iconMuted,
              ),
            ),
          ),
        ],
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
