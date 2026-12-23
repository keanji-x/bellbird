import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import 'lyrics_notebook.dart';

/// Result emitted from [showLyricStationerySheet].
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

/// Pure bracket-free lyric stationery editor (`纯净信纸写词`).
/// - Displays zero `[verse]`/`[chorus]` code brackets on paper.
/// - Displays zero "best duration / seconds" hints.
/// - Left vertical structural margin lines mark `主歌` / `副歌` / `桥段` / `尾声`,
///   and tapping any line pops an inline structure popover with `+ 间奏`.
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
    if (parsed.isEmpty) {
      _blocks = [_EditableBlock(kind: LyricSectionKind.verse, text: '')];
    } else {
      _blocks = [
        for (final b in parsed) _EditableBlock(kind: b.kind, text: b.text),
      ];
    }
  }

  @override
  void dispose() {
    _titleCtrl.dispose();
    for (final b in _blocks) {
      b.dispose();
    }
    super.dispose();
  }

  String _compileCurrent() {
    return compileBlocksToLyrics([
      for (final b in _blocks)
        LyricBlock(kind: b.kind, text: b.controller.text),
    ]);
  }

  void _finish({required bool saveAndSing}) {
    final compiled = _compileCurrent();
    if (compiled.isEmpty && !saveAndSing) {
      Navigator.of(context).pop();
      return;
    }
    HapticFeedback.lightImpact();
    final fallbackTitle = compiled
        .split('\n')
        .firstWhere(
          (l) => l.trim().isNotEmpty && !l.trim().startsWith('['),
          orElse: () => 'Untitled',
        )
        .trim();
    final title = _titleCtrl.text.trim().isNotEmpty
        ? _titleCtrl.text.trim()
        : (fallbackTitle.length > 16
              ? fallbackTitle.substring(0, 16)
              : fallbackTitle);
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
    // Natural double-newline paragraph split creates a fresh stanza cleanly.
    if (value.contains('\n\n')) {
      final parts = value.split('\n\n');
      final first = parts.first;
      final rest = parts.sublist(1).join('\n\n').trimLeft();
      setState(() {
        _blocks[index].controller.value = TextEditingValue(
          text: first,
          selection: TextSelection.collapsed(offset: first.length),
        );
        _blocks.insert(
          index + 1,
          _EditableBlock(kind: LyricSectionKind.verse, text: rest),
        );
        _openMenuIndex = null;
      });
    }
  }

  void _setKind(int index, LyricSectionKind kind) {
    HapticFeedback.selectionClick();
    setState(() {
      _blocks[index].kind = kind;
      _openMenuIndex = null;
    });
  }

  void _insertInterludeAfter(int index) {
    HapticFeedback.selectionClick();
    setState(() {
      _blocks.insert(
        index + 1,
        _EditableBlock(kind: LyricSectionKind.instrumental, text: ''),
      );
      if (index + 2 >= _blocks.length) {
        _blocks.add(_EditableBlock(kind: LyricSectionKind.verse, text: ''));
      }
      _openMenuIndex = null;
    });
  }

  void _removeBlock(int index) {
    if (_blocks.length <= 1) {
      _blocks[0].controller.clear();
      setState(() {
        _blocks[0].kind = LyricSectionKind.verse;
        _openMenuIndex = null;
      });
      return;
    }
    HapticFeedback.selectionClick();
    final removed = _blocks.removeAt(index);
    removed.dispose();
    setState(() => _openMenuIndex = null);
  }

  String _kindLabel(AppStrings s, LyricSectionKind kind) => switch (kind) {
    LyricSectionKind.verse => s.radioSectionVerse,
    LyricSectionKind.chorus => s.radioSectionChorus,
    LyricSectionKind.bridge => s.radioSectionBridge,
    LyricSectionKind.outro => s.radioSectionOutro,
    LyricSectionKind.instrumental => s.radioSectionInterlude,
  };

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = sheetInk.withValues(alpha: 0.12);
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;

    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: SheetContainer(
        key: const Key('lyric_stationery_sheet'),
        tint: pal.surfaceFlat,
        title: s.radioWriteLyricsEntry,
        action: TextButton(
          key: const Key('stationery_save_sing_btn'),
          onPressed: () => _finish(saveAndSing: true),
          child: Text(
            s.radioStationerySaveAndSing,
            style: TextStyle(
              color: pal.accent,
              fontSize: 14,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Clean title line
              TextField(
                key: const Key('stationery_title_field'),
                controller: _titleCtrl,
                textAlign: TextAlign.center,
                maxLength: 32,
                style: const TextStyle(
                  color: sheetInk,
                  fontSize: 17,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.4,
                ),
                decoration: InputDecoration(
                  counterText: '',
                  hintText: s.radioStationeryTitleHint,
                  hintStyle: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.50),
                    fontWeight: FontWeight.w400,
                  ),
                  enabledBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: hairline, width: 0.8),
                  ),
                  focusedBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: pal.accent, width: 1.0),
                  ),
                  contentPadding: const EdgeInsets.symmetric(vertical: 8),
                ),
              ),
              const SizedBox(height: 16),
              // Stanza paper rows (zero brackets!)
              for (int i = 0; i < _blocks.length; i++) ...[
                if (_blocks[i].kind == LyricSectionKind.instrumental)
                  _InterludeDividerRow(
                    key: Key('stationery_interlude_$i'),
                    label: s.radioSectionInterlude,
                    accent: pal.accent,
                    onRemove: () => _removeBlock(i),
                  )
                else
                  _VocalStanzaRow(
                    index: i,
                    block: _blocks[i],
                    accent: pal.accent,
                    placeholder: i == 0 ? s.radioStationeryPlaceholder : '',
                    kindLabel: _kindLabel(s, _blocks[i].kind),
                    menuOpen: _openMenuIndex == i,
                    onToggleMenu: () {
                      HapticFeedback.selectionClick();
                      setState(() {
                        _openMenuIndex = _openMenuIndex == i ? null : i;
                      });
                    },
                    onChanged: (v) => _handleTextChanged(i, v),
                    onSelectKind: (k) => _setKind(i, k),
                    onAddInterlude: () => _insertInterludeAfter(i),
                    onRemove: _blocks.length > 1 ? () => _removeBlock(i) : null,
                  ),
                const SizedBox(height: 12),
              ],
              const SizedBox(height: 8),
              Divider(height: 1, thickness: 0.8, color: hairline),
              const SizedBox(height: 8),
              // Subtle bottom footer bar
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioStationeryHint,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: sheetMuted.withValues(alpha: 0.78),
                        fontSize: 11.5,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  TextButton(
                    key: const Key('stationery_save_only_btn'),
                    onPressed: () => _finish(saveAndSing: false),
                    child: Text(
                      s.radioStationerySaveOnly,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 13,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _VocalStanzaRow extends StatelessWidget {
  const _VocalStanzaRow({
    required this.index,
    required this.block,
    required this.accent,
    required this.placeholder,
    required this.kindLabel,
    required this.menuOpen,
    required this.onToggleMenu,
    required this.onChanged,
    required this.onSelectKind,
    required this.onAddInterlude,
    this.onRemove,
  });

  final int index;
  final _EditableBlock block;
  final Color accent;
  final String placeholder;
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
    final showBadge = block.kind != LyricSectionKind.verse;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (menuOpen) ...[
          _StructurePopover(
            key: Key('stationery_popover_$index'),
            activeKind: block.kind,
            accent: accent,
            onSelect: onSelectKind,
            onAddInterlude: onAddInterlude,
            onRemove: onRemove,
          ),
          const SizedBox(height: 6),
        ],
        IntrinsicHeight(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Left vertical structural margin line (>=48dp wide tap handle)
              GestureDetector(
                key: Key('stationery_margin_$index'),
                behavior: HitTestBehavior.opaque,
                onTap: onToggleMenu,
                child: SizedBox(
                  width: 34,
                  child: Padding(
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.end,
                      children: [
                        if (showBadge)
                          Padding(
                            padding: const EdgeInsets.only(right: 4),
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
                        SizedBox(
                          width: 3,
                          child: CustomPaint(
                            painter: _SectionLinePainter(
                              kind: block.kind,
                              accent: accent,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: TextField(
                  key: Key('stationery_block_field_$index'),
                  controller: block.controller,
                  onChanged: onChanged,
                  maxLines: null,
                  minLines: 2,
                  style: const TextStyle(
                    color: sheetInk,
                    fontSize: 15,
                    height: 1.65,
                  ),
                  decoration: InputDecoration(
                    border: InputBorder.none,
                    isDense: true,
                    contentPadding: const EdgeInsets.symmetric(vertical: 4),
                    hintText: placeholder.isEmpty
                        ? s.radioStationeryPlaceholder
                        : placeholder,
                    hintStyle: TextStyle(
                      color: sheetMuted.withValues(alpha: 0.42),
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

class _StructurePopover extends StatelessWidget {
  const _StructurePopover({
    super.key,
    required this.activeKind,
    required this.accent,
    required this.onSelect,
    required this.onAddInterlude,
    this.onRemove,
  });

  final LyricSectionKind activeKind;
  final Color accent;
  final ValueChanged<LyricSectionKind> onSelect;
  final VoidCallback onAddInterlude;
  final VoidCallback? onRemove;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final items = [
      (LyricSectionKind.verse, s.radioSectionVerse),
      (LyricSectionKind.chorus, s.radioSectionChorus),
      (LyricSectionKind.bridge, s.radioSectionBridge),
      (LyricSectionKind.outro, s.radioSectionOutro),
    ];
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
      decoration: BoxDecoration(
        color: sheetBg.withValues(alpha: 0.88),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(
          color: sheetInk.withValues(alpha: 0.16),
          width: 0.8,
        ),
      ),
      child: Wrap(
        spacing: 2,
        runSpacing: 2,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          for (final (kind, label) in items)
            InkWell(
              key: Key('stationery_pick_${kind.wireTag}'),
              borderRadius: BorderRadius.circular(7),
              onTap: () => onSelect(kind),
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
                decoration: BoxDecoration(
                  color: activeKind == kind
                      ? accent.withValues(alpha: 0.22)
                      : Colors.transparent,
                  borderRadius: BorderRadius.circular(7),
                ),
                child: Text(
                  label,
                  style: TextStyle(
                    color: activeKind == kind ? accent : sheetInk,
                    fontSize: 12.5,
                    fontWeight: activeKind == kind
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
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
              child: Text(
                '+ ${s.radioAddInterlude}',
                style: const TextStyle(color: sheetMuted, fontSize: 12.5),
              ),
            ),
          ),
          if (onRemove != null)
            IconButton(
              key: const Key('stationery_remove_block'),
              tooltip: s.radioRemoveBlock,
              onPressed: onRemove,
              padding: EdgeInsets.zero,
              constraints: const BoxConstraints.tightFor(width: 32, height: 32),
              icon: Icon(
                Icons.close_rounded,
                size: 16,
                color: sheetMuted.withValues(alpha: 0.8),
              ),
            ),
        ],
      ),
    );
  }
}

class _SectionLinePainter extends CustomPainter {
  const _SectionLinePainter({required this.kind, required this.accent});

  final LyricSectionKind kind;
  final Color accent;

  @override
  void paint(Canvas canvas, Size size) {
    final x = size.width / 2;
    switch (kind) {
      case LyricSectionKind.verse:
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          Paint()
            ..color = sheetInk.withValues(alpha: 0.22)
            ..strokeWidth = 1.4
            ..strokeCap = StrokeCap.round,
        );
      case LyricSectionKind.chorus:
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          Paint()
            ..color = accent
            ..strokeWidth = 2.2
            ..strokeCap = StrokeCap.round,
        );
      case LyricSectionKind.bridge:
        final p = Paint()
          ..color = accent.withValues(alpha: 0.92)
          ..strokeWidth = 1.8
          ..strokeCap = StrokeCap.round;
        double y = 0;
        while (y < size.height) {
          final end = (y + 6).clamp(0.0, size.height);
          canvas.drawLine(Offset(x, y), Offset(x, end), p);
          y += 11;
        }
      case LyricSectionKind.outro:
        final rect = Rect.fromLTWH(x - 1, 0, 2, size.height);
        canvas.drawLine(
          Offset(x, 0),
          Offset(x, size.height),
          Paint()
            ..shader = LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [accent, accent.withValues(alpha: 0.08)],
            ).createShader(rect)
            ..strokeWidth = 1.8
            ..strokeCap = StrokeCap.round,
        );
      case LyricSectionKind.instrumental:
        break;
    }
  }

  @override
  bool shouldRepaint(_SectionLinePainter old) =>
      old.kind != kind || old.accent != accent;
}

class _InterludeDividerRow extends StatelessWidget {
  const _InterludeDividerRow({
    super.key,
    required this.label,
    required this.accent,
    required this.onRemove,
  });

  final String label;
  final Color accent;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onRemove,
      borderRadius: BorderRadius.circular(8),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 16),
        child: Row(
          children: [
            Expanded(
              child: CustomPaint(
                size: const Size(double.infinity, 2),
                painter: _DottedLinePainter(color: accent.withValues(alpha: 0.35)),
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              child: Text(
                label,
                style: TextStyle(
                  color: sheetMuted.withValues(alpha: 0.85),
                  fontSize: 11.5,
                  letterSpacing: 1.2,
                ),
              ),
            ),
            Expanded(
              child: CustomPaint(
                size: const Size(double.infinity, 2),
                painter: _DottedLinePainter(color: accent.withValues(alpha: 0.35)),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _DottedLinePainter extends CustomPainter {
  const _DottedLinePainter({required this.color});

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()
      ..color = color
      ..strokeWidth = 1.1
      ..strokeCap = StrokeCap.round;
    double x = 0;
    final y = size.height / 2;
    while (x < size.width) {
      canvas.drawCircle(Offset(x, y), 0.9, p);
      x += 5;
    }
  }

  @override
  bool shouldRepaint(_DottedLinePainter old) => old.color != color;
}
