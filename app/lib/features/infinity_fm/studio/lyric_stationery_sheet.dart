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

/// Bracket-free lyric stationery editor (`20 写词`), unified structurally
/// with `08 朗读文本`: etched title field → margin-lined stanza editor →
/// bottom `BraunPrimaryButton` (`保存并演唱`) + secondary link (`仅存词稿 ›`).
Future<LyricStationeryResult?> showLyricStationerySheet({
  required BuildContext context,
  required MorandiPalette palette,
  required String initialTitle,
  required String initialRawLyrics,
  String? existingDraftId,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<LyricStationeryResult>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _LyricStationeryContent(
        palette: palette,
        initialTitle: initialTitle,
        initialRawLyrics: initialRawLyrics,
        existingDraftId: existingDraftId,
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
  });

  final MorandiPalette palette;
  final String initialTitle;
  final String initialRawLyrics;
  final String? existingDraftId;

  @override
  State<_LyricStationeryContent> createState() =>
      _LyricStationeryContentState();
}

class _LyricStationeryContentState extends State<_LyricStationeryContent> {
  late final TextEditingController _titleCtrl;
  late final List<_EditableBlock> _blocks;
  int? _openMenuIndex;

  @override
  void initState() {
    super.initState();
    _titleCtrl = TextEditingController(text: widget.initialTitle);
    final parsed = parseLyricsToBlocks(widget.initialRawLyrics);
    _blocks = parsed.isEmpty
        ? [_EditableBlock(kind: LyricSectionKind.verse, text: '')]
        : [for (final b in parsed) _EditableBlock(kind: b.kind, text: b.text)];
  }

  @override
  void dispose() {
    _titleCtrl.dispose();
    for (final b in _blocks) {
      b.dispose();
    }
    super.dispose();
  }

  void _finish({required bool saveAndSing}) {
    final compiled = compileBlocksToLyrics([
      for (final b in _blocks)
        LyricBlock(kind: b.kind, text: b.controller.text),
    ]);
    if (compiled.isEmpty && !saveAndSing) {
      Navigator.of(context).pop();
      return;
    }
    HapticFeedback.lightImpact();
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
    Navigator.of(context).pop(
      LyricStationeryResult(
        title: title,
        rawLyrics: compiled,
        saveAndSing: saveAndSing,
        existingDraftId: widget.existingDraftId,
      ),
    );
  }

  void _handleTextChanged(int index, String value) {
    final normalized = value.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    final hasTags = _tagTokenRe.hasMatch(normalized);
    final hasBlankSplit = _paragraphSplitRe.hasMatch(normalized);
    if (!hasTags && !hasBlankSplit) return;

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
    });
  }

  String _kindLabel(AppStrings s, LyricSectionKind k) => switch (k) {
    LyricSectionKind.verse => s.radioSectionVerse,
    LyricSectionKind.chorus => s.radioSectionChorus,
    LyricSectionKind.bridge => s.radioSectionBridge,
    LyricSectionKind.outro => s.radioSectionOutro,
    LyricSectionKind.instrumental => s.radioSectionInterlude,
  };

  void _removeAt(int i) {
    if (_blocks.length <= 1) {
      _blocks[0].controller.clear();
      setState(() {
        _blocks[0].kind = LyricSectionKind.verse;
        _openMenuIndex = null;
      });
      return;
    }
    HapticFeedback.selectionClick();
    _blocks.removeAt(i).dispose();
    setState(() => _openMenuIndex = null);
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;

    return Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.of(context).viewInsets.bottom),
      child: BraunSheetScaffold(
        key: const Key('lyric_stationery_sheet'),
        palette: pal,
        title: s.radioWriteLyricsEntry,
        primaryButtonLabel: s.radioStationerySaveAndSing,
        primaryButtonKey: const Key('stationery_save_sing_btn'),
        onPrimaryPressed: () => _finish(saveAndSing: true),
        secondaryLinkLabel: '${s.radioStationerySaveOnly} ›',
        secondaryLinkKey: const Key('stationery_save_only_btn'),
        onSecondaryLink: () => _finish(saveAndSing: false),
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              BraunEtchedField(
                palette: pal,
                fieldKey: const Key('stationery_title_field'),
                controller: _titleCtrl,
                maxLength: 32,
                hintText: s.radioStationeryTitleHint,
              ),
              const SizedBox(height: 16),
              for (var i = 0; i < _blocks.length; i++) ...[
                if (_blocks[i].kind == LyricSectionKind.instrumental)
                  _InterludeRow(
                    key: Key('stationery_interlude_$i'),
                    palette: pal,
                    label: s.radioSectionInterlude,
                    onRemove: () => _removeAt(i),
                  )
                else
                  _StanzaRow(
                    index: i,
                    palette: pal,
                    block: _blocks[i],
                    kindLabel: _kindLabel(s, _blocks[i].kind),
                    menuOpen: _openMenuIndex == i,
                    onToggleMenu: () => setState(
                      () => _openMenuIndex = _openMenuIndex == i ? null : i,
                    ),
                    onChanged: (v) => _handleTextChanged(i, v),
                    onSelectKind: (k) {
                      HapticFeedback.selectionClick();
                      setState(() {
                        _blocks[i].kind = k;
                        _openMenuIndex = null;
                      });
                    },
                    onAddInterlude: () {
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
                      });
                    },
                    onRemove: _blocks.length > 1 ? () => _removeAt(i) : null,
                  ),
                const SizedBox(height: 10),
              ],
              const SizedBox(height: 6),
              Text(
                s.radioStationeryHint,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: pal.iconMuted,
                  fontSize: 11.5,
                  height: 1.4,
                ),
              ),
            ],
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
    required this.kindLabel,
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
  final String kindLabel;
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
    final showBadge = block.kind != LyricSectionKind.verse;
    final verticalBadge = showBadge && kindLabel.characters.length <= 2;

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
                    onTap: () => onSelectKind(kind),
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
                  onTap: onAddInterlude,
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
                    onPressed: onRemove,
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
        Stack(
          children: [
            Positioned(
              left: 0,
              top: 0,
              bottom: 0,
              width: 34,
              child: GestureDetector(
                key: Key('stationery_margin_$index'),
                behavior: HitTestBehavior.opaque,
                onTap: onToggleMenu,
                child: Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.end,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      if (verticalBadge)
                        Padding(
                          padding: const EdgeInsets.only(right: 4),
                          child: Center(
                            child: SizedBox(
                              width: 14,
                              child: Text(
                                kindLabel,
                                textAlign: TextAlign.center,
                                style: TextStyle(
                                  color: accent,
                                  fontSize: 9.5,
                                  height: 1.15,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                          ),
                        ),
                      SizedBox(
                        width: 3,
                        child: CustomPaint(
                          painter: _SectionLinePainter(
                            palette: palette,
                            kind: block.kind,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.only(left: 46),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (showBadge && !verticalBadge)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 2),
                      child: Text(
                        kindLabel,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: accent,
                          fontSize: 10.5,
                          fontWeight: FontWeight.w600,
                          letterSpacing: 0.4,
                        ),
                      ),
                    ),
                  TextField(
                    key: Key('stationery_block_field_$index'),
                    controller: block.controller,
                    onChanged: onChanged,
                    maxLines: null,
                    minLines: 2,
                    cursorColor: accent,
                    style: TextStyle(
                      color: palette.ink,
                      fontSize: 15,
                      height: 1.65,
                    ),
                    decoration: InputDecoration(
                      border: InputBorder.none,
                      isDense: true,
                      contentPadding: const EdgeInsets.symmetric(vertical: 4),
                      hintText: s.radioStationeryPlaceholder,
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
            ..strokeWidth = 2.2,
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
