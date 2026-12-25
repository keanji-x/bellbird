import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_script_stage.dart';
import '../../core/design/morandi_palettes.dart';
import 'reading_language_policy.dart';

/// Returns true when the active reading language, locale, or transcript
/// contains Southeast Asian tall-script characters (Thai, Lao, Myanmar, Khmer)
/// whose stacked above/below vowels and tone marks clip vertically at tight
/// CJK/Latin line metrics.
bool usesTallScriptMetrics(
  Locale? locale,
  List<String> lines, {
  String? readingLanguageCode,
}) {
  if (isTallScriptLanguage(readingLanguageCode)) return true;
  if (locale?.languageCode.toLowerCase() == 'th') return true;
  for (final line in lines) {
    for (final rune in line.runes) {
      if ((rune >= 0x0E00 && rune <= 0x0EFF) ||
          (rune >= 0x1000 && rune <= 0x109F) ||
          (rune >= 0x1780 && rune <= 0x17FF)) {
        return true;
      }
    }
  }
  return false;
}

/// Direction-B Swiss focal reading window backed by the unified
/// [BraunScriptStage]. Preserves click-to-jump, tall-script metrics,
/// long-script zero-animation scroll anchoring, and stateful identity.
class ReadingWindow extends StatefulWidget {
  const ReadingWindow({
    super.key,
    required this.lines,
    required this.activeLine,
    required this.ink,
    required this.onSelect,
    this.palette,
    this.metaTitle,
    this.readingLanguageCode,
    this.metaActionLabel,
    this.onTapMetaAction,
    this.metaActionKey,
    this.metaActionSemanticLabel,
    this.metaFootnote,
    this.metaFootnoteKey,
  });

  final List<String> lines;
  final int activeLine;
  final Color ink;
  final ValueChanged<int> onSelect;
  final MorandiPalette? palette;
  final String? metaTitle;
  final String? readingLanguageCode;
  final String? metaActionLabel;
  final VoidCallback? onTapMetaAction;
  final Key? metaActionKey;
  final String? metaActionSemanticLabel;
  final String? metaFootnote;
  final Key? metaFootnoteKey;

  @override
  State<ReadingWindow> createState() => _ReadingWindowState();
}

class _ReadingWindowState extends State<ReadingWindow> {
  final _scroll = ScrollController();
  final _activeHeroKey = GlobalKey();

  @override
  void initState() {
    super.initState();
    _scheduleEnsureVisible();
  }

  @override
  void didUpdateWidget(ReadingWindow oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.activeLine != widget.activeLine ||
        oldWidget.lines.length != widget.lines.length) {
      _scheduleEnsureVisible();
    }
  }

  void _scheduleEnsureVisible() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final heroCtx = _activeHeroKey.currentContext;
      if (heroCtx != null) {
        final box = heroCtx.findRenderObject() as RenderBox?;
        final vp = _scroll.hasClients ? _scroll.position.viewportDimension : 0.0;
        // Solve `align * (vp - h) + h/2 = 0.40 * vp` so single- and multi-line
        // hero sentences anchor their vertical center at the exact same band.
        final double alignment =
            (box != null && box.hasSize && vp > box.size.height && vp > 0)
            ? ((0.40 * vp - box.size.height * 0.5) / (vp - box.size.height))
                  .clamp(0.0, 1.0)
            : 0.36;
        Scrollable.ensureVisible(
          heroCtx,
          alignment: alignment,
          duration: Duration.zero,
        );
      }
    });
  }

  @override
  void dispose() {
    _scroll.dispose();
    super.dispose();
  }

  MorandiPalette _effectivePalette() {
    final base = widget.palette ?? MorandiPalette.slateMist;
    if (base.ink == widget.ink) return base;
    return MorandiPalette(
      key: base.key,
      name: base.name,
      surfaceTop: base.surfaceTop,
      surfaceBottom: base.surfaceBottom,
      accent: base.accent,
      ink: widget.ink,
      inkSecondary: widget.ink.withValues(alpha: 0.78),
      paletteIndex: base.paletteIndex,
      isLight: base.isLight,
      seedHue: base.seedHue,
      surfaceMid: base.surfaceMid,
      sheetBackground: base.sheetBackground,
      hairline: base.hairline,
      iconMuted: base.iconMuted,
      ctaFill: base.ctaFill,
      ctaInk: base.ctaInk,
      dialBedTop: base.dialBedTop,
      dialBedMid: base.dialBedMid,
      dialBedBot: base.dialBedBot,
      dialInk: base.dialInk,
      dialNeedle: base.dialNeedle,
      dispCool: base.dispCool,
      dispWarm: base.dispWarm,
      shadowColor: base.shadowColor,
      seamDark: base.seamDark,
      seamLight: base.seamLight,
    );
  }

  @override
  Widget build(BuildContext context) {
    final pal = _effectivePalette();
    final total = widget.lines.length;
    if (total == 0) {
      return BraunScriptStage(palette: pal, scrollController: _scroll);
    }

    final safeActive = widget.activeLine.clamp(0, total - 1);
    final prevLines = safeActive > 0
        ? widget.lines.sublist(0, safeActive)
        : const <String>[];
    final heroLines = [widget.lines[safeActive]];
    final nextLines = safeActive + 1 < total
        ? widget.lines.sublist(safeActive + 1)
        : const <String>[];
    final tallScript = usesTallScriptMetrics(
      Localizations.maybeLocaleOf(context),
      widget.lines,
      readingLanguageCode: widget.readingLanguageCode,
    );
    final isRtl = isRtlLanguageOrText(widget.readingLanguageCode, widget.lines);
    final title = widget.metaTitle?.trim() ?? '';
    final indexLabel = '${safeActive + 1} / $total';
    final metaLabel = title.isNotEmpty ? '$title · $indexLabel' : indexLabel;

    return LayoutBuilder(
      builder: (context, bounds) {
        final topPad = (bounds.maxHeight * 0.36).clamp(24.0, 220.0);
        final bottomPad = (bounds.maxHeight * 0.48).clamp(32.0, 280.0);
        return Align(
          alignment: isRtl ? Alignment.topRight : Alignment.topLeft,
          child: BraunScriptStage(
            palette: pal,
            metaLabel: metaLabel,
            metaActionLabel: widget.metaActionLabel,
            onTapMetaAction: widget.onTapMetaAction,
            metaActionKey: widget.metaActionKey,
            metaActionSemanticLabel: widget.metaActionSemanticLabel,
            metaFootnote: widget.metaFootnote,
            metaFootnoteKey: widget.metaFootnoteKey,
            metaAtTop: false,
            prevLines: prevLines,
            heroLines: heroLines,
            nextLines: nextLines,
            activeHeroKey: _activeHeroKey,
            lineHeight: tallScript ? 1.48 : 1.32,
            letterSpacing: tallScript ? 0.0 : null,
            textDirection: isRtl ? TextDirection.rtl : null,
            scrollController: _scroll,
            padding: EdgeInsets.fromLTRB(26, topPad, isRtl ? 58 : 34, bottomPad),
            onTapPrevIndex: widget.onSelect,
            onTapHero: (_) => widget.onSelect(safeActive),
            onTapNext: (i) => widget.onSelect(safeActive + 1 + i),
          ),
        );
      },
    );
  }
}
