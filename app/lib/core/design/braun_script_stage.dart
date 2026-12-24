import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Unified Direction-B Swiss focal typography stage (Element 4) shared by TTS
/// reading (`07`) and Infinity FM lyrics (`16`).
///
/// Pure `StatelessWidget` with zero animations. Handles empty copy, missing
/// context lines, and long multi-line Chinese paragraphs without overflow.
class BraunScriptStage extends StatelessWidget {
  const BraunScriptStage({
    super.key,
    required this.palette,
    this.metaLabel,
    this.metaAtTop = false,
    this.prevLine,
    this.heroLines = const [],
    this.nextLines = const [],
    this.onTap,
    this.scrollController,
    this.padding = const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
  });

  final MorandiPalette palette;
  final String? metaLabel;
  final bool metaAtTop;
  final String? prevLine;
  final List<String> heroLines;
  final List<String> nextLines;
  final VoidCallback? onTap;
  final ScrollController? scrollController;
  final EdgeInsetsGeometry padding;

  Widget _buildMeta() {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 5,
          height: 5,
          decoration: BoxDecoration(
            color: palette.accent,
            shape: BoxShape.circle,
          ),
        ),
        const SizedBox(width: 8),
        Flexible(
          child: Text(
            metaLabel!,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              color: palette.iconMuted,
              fontSize: 12,
              fontWeight: FontWeight.w500,
              letterSpacing: 0.3,
            ),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final hasMeta = metaLabel != null && metaLabel!.isNotEmpty;
    final hasPrev = prevLine != null && prevLine!.isNotEmpty;

    final children = <Widget>[
      if (hasMeta && metaAtTop) ...[
        _buildMeta(),
        const SizedBox(height: 14),
      ],
      if (hasPrev) ...[
        Text(
          prevLine!,
          style: TextStyle(
            color: palette.ink.withValues(alpha: 0.78),
            fontSize: 14.5,
            fontWeight: FontWeight.w400,
            height: 1.48,
          ),
        ),
        const SizedBox(height: 12),
      ],
      for (var i = 0; i < heroLines.length; i++) ...[
        if (i > 0) const SizedBox(height: 6),
        Text(
          heroLines[i],
          style: TextStyle(
            color: i == 0 ? palette.ink : palette.ink.withValues(alpha: 0.88),
            fontSize: i == 0 ? 26 : 22,
            fontWeight: i == 0 ? FontWeight.w700 : FontWeight.w600,
            height: i == 0 ? 1.36 : 1.38,
            letterSpacing: i == 0 ? -0.3 : -0.15,
          ),
        ),
      ],
      if (nextLines.isNotEmpty) const SizedBox(height: 14),
      for (var i = 0; i < nextLines.length; i++) ...[
        if (i > 0) const SizedBox(height: 8),
        Text(
          nextLines[i],
          style: TextStyle(
            color: palette.ink.withValues(alpha: i == 0 ? 0.76 : 0.72),
            fontSize: i == 0 ? 14.5 : 13.5,
            fontWeight: FontWeight.w400,
            height: 1.48,
          ),
        ),
      ],
      if (hasMeta && !metaAtTop) ...[
        const SizedBox(height: 18),
        _buildMeta(),
      ],
    ];

    Widget stage = SingleChildScrollView(
      controller: scrollController,
      padding: padding,
      child: Align(
        alignment: Alignment.centerLeft,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: children,
        ),
      ),
    );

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
