import 'package:material_ui/material_ui.dart';

/// Returns true when the active locale or transcript contains Southeast Asian
/// tall-script characters (Thai, Lao, Myanmar, Khmer) whose stacked above/below
/// vowels and tone marks clip vertically at tight CJK/Latin line metrics.
bool usesTallScriptMetrics(Locale? locale, List<String> lines) {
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

/// A scrollable transcript. Keep a little more context below the current line.
class ReadingWindow extends StatefulWidget {
  const ReadingWindow({
    super.key,
    required this.lines,
    required this.activeLine,
    required this.ink,
    required this.onSelect,
  });
  final List<String> lines;
  final int activeLine;
  final Color ink;
  final ValueChanged<int> onSelect;

  @override
  State<ReadingWindow> createState() => _ReadingWindowState();
}

class _ReadingWindowState extends State<ReadingWindow> {
  final _scroll = ScrollController();
  double _extent = 0;
  int? _focused;

  @override
  void dispose() {
    _scroll.dispose();
    super.dispose();
  }

  void _align(double extent) {
    if (_extent == extent && _focused == widget.activeLine) return;
    final animate =
        _extent == extent && !MediaQuery.disableAnimationsOf(context);
    _extent = extent;
    _focused = widget.activeLine;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_scroll.hasClients) return;
      final target = (widget.activeLine * _extent).clamp(
        0.0,
        _scroll.position.maxScrollExtent,
      );
      if (animate) {
        _scroll.animateTo(
          target,
          duration: const Duration(milliseconds: 360),
          curve: Curves.easeOutCubic,
        );
      } else {
        _scroll.jumpTo(target);
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final size = MediaQuery.textScalerOf(context).scale(19);
    final tallScript = usesTallScriptMetrics(
      Localizations.maybeLocaleOf(context),
      widget.lines,
    );
    final lineHeight = tallScript ? 1.48 : 1.27;
    final letterSpacing = tallScript ? 0.0 : 0.3;
    return LayoutBuilder(
      builder: (context, bounds) {
        final height = bounds.maxHeight;
        final extent = tallScript
            ? (size * 3.15 + 4).clamp(68.0, double.infinity)
            : (size * 2.6 + 2).clamp(56.0, double.infinity);
        final focus = height * 0.40;
        _align(extent);
        return ShaderMask(
          blendMode: BlendMode.dstIn,
          shaderCallback: (bounds) => const LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [
              Colors.transparent,
              Colors.white,
              Colors.white,
              Colors.transparent,
            ],
            stops: [0, 0.16, 0.82, 1],
          ).createShader(bounds),
          child: ListView.builder(
            controller: _scroll,
            physics: const ClampingScrollPhysics(),
            itemExtent: extent,
            itemCount: widget.lines.length,
            padding: EdgeInsets.only(
              top: (focus - extent / 2).clamp(0.0, height),
              bottom: (height - focus - extent / 2).clamp(0.0, height),
            ),
            itemBuilder: (context, index) {
              final distance = (widget.activeLine - index).abs();
              final alpha = switch (distance) {
                0 => 1.0,
                1 => 0.64,
                2 => 0.46,
                _ => 0.39,
              };
              return GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () => widget.onSelect(index),
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 40),
                  child: Center(
                    child: AnimatedDefaultTextStyle(
                      duration: const Duration(milliseconds: 240),
                      style: TextStyle(
                        fontFamily: Theme.of(context)
                            .textTheme
                            .bodyMedium
                            ?.fontFamily,
                        color: widget.ink.withValues(alpha: alpha),
                        fontWeight: distance == 0
                            ? FontWeight.w500
                            : FontWeight.w400,
                        fontSize: distance == 0 ? 19 : 18,
                        height: lineHeight,
                        letterSpacing: letterSpacing,
                      ),
                      child: Text(
                        widget.lines[index],
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        textAlign: TextAlign.center,
                      ),
                    ),
                  ),
                ),
              );
            },
          ),
        );
      },
    );
  }
}
