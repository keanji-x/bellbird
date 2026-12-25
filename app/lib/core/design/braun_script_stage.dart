import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Unified Direction-B Swiss focal typography stage (Element 4) shared by TTS
/// reading (`07`) and Infinity FM lyrics (`16`).
///
/// Pure `StatelessWidget` with zero animations. Handles empty copy, missing
/// context lines, tall-script line metrics, and long multi-line paragraphs
/// without overflow.
class BraunScriptStage extends StatelessWidget {
  const BraunScriptStage({
    super.key,
    required this.palette,
    this.metaLabel,
    this.metaActionLabel,
    this.onTapMetaAction,
    this.metaActionKey,
    this.metaActionSemanticLabel,
    this.metaFootnote,
    this.metaFootnoteKey,
    this.metaAtTop = false,
    this.prevLine,
    this.prevLines,
    this.heroLines = const [],
    this.nextLines = const [],
    this.lineHeight,
    this.letterSpacing,
    this.textDirection,
    this.onTap,
    this.onTapPrev,
    this.onTapPrevIndex,
    this.onTapHero,
    this.onTapNext,
    this.activeHeroKey,
    this.scrollController,
    this.prevStanzaBreaks,
    this.nextStanzaBreaks,
    this.prevToHeroGap,
    this.heroToNextGap,
    this.prevLineAlpha,
    this.nextLineAlpha,
    this.padding = const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
  });

  final MorandiPalette palette;
  final String? metaLabel;
  final String? metaActionLabel;
  final VoidCallback? onTapMetaAction;
  final Key? metaActionKey;
  final String? metaActionSemanticLabel;
  final String? metaFootnote;
  final Key? metaFootnoteKey;
  final bool metaAtTop;
  final String? prevLine;
  final List<String>? prevLines;
  final List<String> heroLines;
  final List<String> nextLines;
  final double? lineHeight;
  final double? letterSpacing;
  final TextDirection? textDirection;
  final VoidCallback? onTap;
  final VoidCallback? onTapPrev;
  final ValueChanged<int>? onTapPrevIndex;
  final ValueChanged<int>? onTapHero;
  final ValueChanged<int>? onTapNext;
  final GlobalKey? activeHeroKey;
  final ScrollController? scrollController;
  final Set<int>? prevStanzaBreaks;
  final Set<int>? nextStanzaBreaks;
  final double? prevToHeroGap;
  final double? heroToNextGap;
  final double? prevLineAlpha;
  final double? nextLineAlpha;
  final EdgeInsetsGeometry padding;

  Widget _buildMeta() {
    final hasAction = metaActionLabel != null && metaActionLabel!.isNotEmpty;
    final hasLabel = metaLabel != null && metaLabel!.isNotEmpty;
    final hasFootnote = metaFootnote != null && metaFootnote!.isNotEmpty;
    final metaStyle = TextStyle(
      color: palette.iconMuted,
      fontSize: 12,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.3,
      fontFeatures: const [FontFeature.tabularFigures()],
    );
    final dot = Container(
      width: 5,
      height: 5,
      decoration: BoxDecoration(
        color: palette.accent,
        shape: BoxShape.circle,
      ),
    );

    if (!hasAction && !hasFootnote) {
      return Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          dot,
          const SizedBox(width: 8),
          Flexible(
            child: Text(
              metaLabel!,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: metaStyle,
            ),
          ),
        ],
      );
    }

    return Padding(
      padding: EdgeInsetsDirectional.only(
        end: textDirection == TextDirection.rtl ? 0 : 24,
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Wrap(
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            runSpacing: 2,
            children: [
              dot,
              if (hasAction)
                Semantics(
                  button: onTapMetaAction != null,
                  label: metaActionSemanticLabel ?? metaActionLabel,
                  child: GestureDetector(
                    key: metaActionKey,
                    behavior: HitTestBehavior.opaque,
                    onTap: onTapMetaAction,
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(
                        minWidth: 44,
                        minHeight: 44,
                      ),
                      child: Align(
                        widthFactor: 1.0,
                        alignment: AlignmentDirectional.centerStart,
                        child: DecoratedBox(
                          decoration: BoxDecoration(
                            border: Border(
                              bottom: BorderSide(
                                color: palette.inkSecondary.withValues(alpha: 0.45),
                                width: 0.9,
                              ),
                            ),
                          ),
                          child: Padding(
                            padding: const EdgeInsets.only(bottom: 1.5),
                            child: Text(
                              metaActionLabel!,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                color: palette.inkSecondary,
                                fontSize: 12,
                                fontWeight: FontWeight.w500,
                                letterSpacing: 0.25,
                                fontFeatures: const [FontFeature.tabularFigures()],
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              if (hasLabel)
                Text(
                  hasAction ? '·  $metaLabel' : metaLabel!,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: metaStyle,
                ),
            ],
          ),
          if (hasFootnote)
            Padding(
              padding: const EdgeInsets.only(top: 2),
              child: Text(
                metaFootnote!,
                key: metaFootnoteKey,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: palette.iconMuted,
                  fontSize: 11.5,
                  height: 1.35,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _maybeTappable(Widget child, VoidCallback? callback) {
    if (callback == null) return child;
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: callback,
      child: child,
    );
  }

  @override
  Widget build(BuildContext context) {
    final hasAction = metaActionLabel != null && metaActionLabel!.isNotEmpty;
    final hasMeta =
        (metaLabel != null && metaLabel!.isNotEmpty) ||
        hasAction ||
        (metaFootnote != null && metaFootnote!.isNotEmpty);
    final effectivePrevLines = prevLines ??
        ((prevLine != null && prevLine!.isNotEmpty)
            ? [prevLine!]
            : const <String>[]);
    final heroPrimaryHeight = lineHeight ?? 1.36;
    final heroSecondaryHeight = lineHeight ?? 1.38;
    final contextHeight = lineHeight ?? 1.48;
    final heroPrimarySpacing = letterSpacing ?? -0.3;
    final heroSecondarySpacing = letterSpacing ?? -0.15;

    final children = <Widget>[
      if (hasMeta && metaAtTop) ...[
        _buildMeta(),
        const SizedBox(height: 14),
      ],
      for (var i = 0; i < effectivePrevLines.length; i++) ...[
        if (i > 0)
          SizedBox(
            height: (prevStanzaBreaks?.contains(i) ?? false) ? 16 : 8,
          ),
        _maybeTappable(
          Text(
            effectivePrevLines[i],
            style: TextStyle(
              color: palette.ink.withValues(
                alpha: prevLineAlpha ??
                    (i == effectivePrevLines.length - 1 ? 0.78 : 0.72),
              ),
              fontSize: 14.5,
              fontWeight: FontWeight.w400,
              height: contextHeight,
              letterSpacing: letterSpacing,
            ),
          ),
          onTapPrevIndex != null
              ? () => onTapPrevIndex!(i)
              : (i == effectivePrevLines.length - 1 ? onTapPrev : null),
        ),
      ],
      if (effectivePrevLines.isNotEmpty)
        SizedBox(height: prevToHeroGap ?? 12),
      for (var i = 0; i < heroLines.length; i++) ...[
        if (i > 0) const SizedBox(height: 6),
        _maybeTappable(
          Text(
            heroLines[i],
            key: i == 0 ? activeHeroKey : null,
            style: TextStyle(
              color: i == 0 ? palette.ink : palette.ink.withValues(alpha: 0.88),
              fontSize: i == 0 ? 26 : 22,
              fontWeight: i == 0 ? FontWeight.w700 : FontWeight.w600,
              height: i == 0 ? heroPrimaryHeight : heroSecondaryHeight,
              letterSpacing: i == 0 ? heroPrimarySpacing : heroSecondarySpacing,
            ),
          ),
          onTapHero == null ? null : () => onTapHero!(i),
        ),
      ],
      if (nextLines.isNotEmpty) SizedBox(height: heroToNextGap ?? 14),
      for (var i = 0; i < nextLines.length; i++) ...[
        if (i > 0)
          SizedBox(
            height: (nextStanzaBreaks?.contains(i) ?? false) ? 16 : 8,
          ),
        _maybeTappable(
          Text(
            nextLines[i],
            style: TextStyle(
              color: palette.ink.withValues(
                alpha: nextLineAlpha ?? (i == 0 ? 0.76 : 0.72),
              ),
              fontSize: i == 0 ? 14.5 : 13.5,
              fontWeight: FontWeight.w400,
              height: contextHeight,
              letterSpacing: letterSpacing,
            ),
          ),
          onTapNext == null ? null : () => onTapNext!(i),
        ),
      ],
      if (hasMeta && !metaAtTop) ...[
        SizedBox(height: hasAction ? 6 : 18),
        _buildMeta(),
      ],
    ];

    final isRtl = textDirection == TextDirection.rtl;
    Widget stage = SingleChildScrollView(
      controller: scrollController,
      padding: padding,
      child: Align(
        alignment: AlignmentDirectional.centerStart,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: children,
        ),
      ),
    );

    if (textDirection != null) {
      stage = Directionality(textDirection: textDirection!, child: stage);
    } else if (isRtl) {
      stage = Directionality(textDirection: TextDirection.rtl, child: stage);
    }

    if (onTap != null) {
      stage = GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: stage,
      );
    }
    return stage;
  }
}
