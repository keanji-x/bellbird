import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Unified 48dp solid primary action button (Element 9) with an optional
/// centered, un-underlined secondary text link underneath.
///
/// Strictly animation-free (no `AnimationController`, `Ticker`, or `Timer`).
class BraunPrimaryButton extends StatelessWidget {
  const BraunPrimaryButton({
    super.key,
    required this.palette,
    required this.label,
    required this.onPressed,
    this.enabled = true,
    this.busy = false,
    this.secondaryLinkLabel,
    this.onSecondaryLink,
    this.buttonKey,
    this.secondaryLinkKey,
  });

  final MorandiPalette palette;
  final String label;
  final VoidCallback? onPressed;
  final bool enabled;
  final bool busy;
  final String? secondaryLinkLabel;
  final VoidCallback? onSecondaryLink;
  final Key? buttonKey;
  final Key? secondaryLinkKey;

  @override
  Widget build(BuildContext context) {
    final interactive = enabled && !busy && onPressed != null;
    final bg = interactive
        ? palette.ctaFill
        : palette.ctaFill.withValues(alpha: 0.62);
    final fg = interactive
        ? palette.ctaInk
        : palette.ctaInk.withValues(alpha: 0.92);
    final showSecondary =
        secondaryLinkLabel != null && secondaryLinkLabel!.isNotEmpty;

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Semantics(
          button: true,
          enabled: interactive,
          label: label,
          child: SizedBox(
            height: 48,
            child: Material(
              key: buttonKey,
              color: bg,
              borderRadius: BorderRadius.circular(12),
              clipBehavior: Clip.antiAlias,
              child: InkWell(
                onTap: interactive ? onPressed : null,
                splashColor: palette.ctaInk.withValues(alpha: 0.12),
                highlightColor: palette.ctaInk.withValues(alpha: 0.08),
                child: Center(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 16),
                    child: Text(
                      busy && !label.endsWith('…') && !label.endsWith('...')
                          ? '$label…'
                          : label,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: fg,
                        fontSize: 15.5,
                        fontWeight: FontWeight.w600,
                        letterSpacing: 0.1,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
        if (showSecondary) ...[
          const SizedBox(height: 6),
          Center(
            child: Semantics(
              button: onSecondaryLink != null,
              enabled: onSecondaryLink != null,
              label: secondaryLinkLabel,
              child: InkWell(
                key: secondaryLinkKey,
                onTap: onSecondaryLink,
                borderRadius: BorderRadius.circular(8),
                splashColor: palette.ink.withValues(alpha: 0.08),
                highlightColor: palette.ink.withValues(alpha: 0.05),
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 44),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 8,
                    ),
                    child: Center(
                      widthFactor: 1.0,
                      heightFactor: 1.0,
                      child: Text(
                        secondaryLinkLabel!,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: onSecondaryLink != null
                              ? palette.iconMuted
                              : palette.iconMuted.withValues(alpha: 0.55),
                          fontSize: 13,
                          fontWeight: FontWeight.w500,
                          decoration: TextDecoration.none,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }
}

/// Section eyebrow label with an optional right-aligned lightweight text link.
class BraunSectionLabel extends StatelessWidget {
  const BraunSectionLabel({
    super.key,
    required this.palette,
    required this.label,
    this.trailingActionLabel,
    this.onTrailingAction,
    this.trailingKey,
    this.padding = const EdgeInsets.only(top: 12, bottom: 6),
  });

  final MorandiPalette palette;
  final String label;
  final String? trailingActionLabel;
  final VoidCallback? onTrailingAction;
  final Key? trailingKey;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) {
    final hasTrailing =
        trailingActionLabel != null && trailingActionLabel!.isNotEmpty;
    return Padding(
      padding: padding,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: palette.iconMuted,
                fontSize: 12,
                fontWeight: FontWeight.w600,
                letterSpacing: 0.3,
              ),
            ),
          ),
          if (hasTrailing) ...[
            const SizedBox(width: 12),
            Flexible(
              child: Semantics(
                button: onTrailingAction != null,
                enabled: onTrailingAction != null,
                label: trailingActionLabel,
                child: InkWell(
                  key: trailingKey,
                  onTap: onTrailingAction,
                  borderRadius: BorderRadius.circular(6),
                  splashColor: palette.ink.withValues(alpha: 0.08),
                  highlightColor: palette.ink.withValues(alpha: 0.05),
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(6, 4, 0, 4),
                    child: Text(
                      trailingActionLabel!,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      textAlign: TextAlign.end,
                      style: TextStyle(
                        color: palette.iconMuted,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w500,
                        decoration: TextDecoration.none,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

/// Unified L1 `0.8px` etched hairline list row (Element 10).
///
/// Enforces the single color semantic rule: [trailingText] uses
/// `palette.accent` **only** when [isActiveState] is `true`; all navigation,
/// hints, and read-only metadata use `palette.iconMuted`.
class BraunEtchedRow extends StatelessWidget {
  const BraunEtchedRow({
    super.key,
    required this.palette,
    required this.title,
    this.subtitle,
    this.leading,
    this.leadingDotColor,
    this.trailingText,
    this.isActiveState = false,
    this.showChevron = false,
    this.onTap,
    this.showTopBorder = false,
    this.showBottomBorder = true,
    this.contentPadding = const EdgeInsets.symmetric(vertical: 12),
    this.trailingKey,
    this.titleMaxLines = 2,
    this.subtitleMaxLines = 2,
    this.minHeight = 52,
  });

  final MorandiPalette palette;
  final String title;
  final String? subtitle;
  final Widget? leading;
  final Color? leadingDotColor;
  final String? trailingText;
  final bool isActiveState;
  final bool showChevron;
  final VoidCallback? onTap;
  final bool showTopBorder;
  final bool showBottomBorder;
  final EdgeInsetsGeometry contentPadding;
  final Key? trailingKey;
  final int titleMaxLines;
  final int subtitleMaxLines;
  final double minHeight;

  @override
  Widget build(BuildContext context) {
    final border = Border(
      top: showTopBorder
          ? BorderSide(color: palette.hairline, width: 0.8)
          : BorderSide.none,
      bottom: showBottomBorder
          ? BorderSide(color: palette.hairline, width: 0.8)
          : BorderSide.none,
    );
    final trailingColor = isActiveState ? palette.accent : palette.iconMuted;
    final hasTrailing =
        (trailingText != null && trailingText!.isNotEmpty) || showChevron;

    final rowContent = ConstrainedBox(
      constraints: BoxConstraints(minHeight: minHeight),
      child: Container(
        decoration: BoxDecoration(border: border),
        padding: contentPadding,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final trailingMaxW = constraints.maxWidth.isFinite
                ? constraints.maxWidth * 0.42
                : double.infinity;
            return Row(
              children: [
                if (leading != null) ...[
                  SizedBox(width: 22, child: Center(child: leading)),
                  const SizedBox(width: 14),
                ] else if (leadingDotColor != null) ...[
                  Container(
                    width: 8,
                    height: 8,
                    decoration: BoxDecoration(
                      color: leadingDotColor,
                      shape: BoxShape.circle,
                    ),
                  ),
                  const SizedBox(width: 12),
                ],
                Expanded(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        title,
                        maxLines: titleMaxLines,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: palette.ink,
                          fontSize: 15.5,
                          fontWeight: FontWeight.w500,
                          height: 1.28,
                        ),
                      ),
                      if (subtitle != null && subtitle!.isNotEmpty) ...[
                        const SizedBox(height: 3),
                        Text(
                          subtitle!,
                          maxLines: subtitleMaxLines,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: palette.iconMuted,
                            fontSize: 13,
                            fontWeight: FontWeight.w400,
                            height: 1.32,
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
                if (hasTrailing) ...[
                  const SizedBox(width: 12),
                  ConstrainedBox(
                    constraints: BoxConstraints(maxWidth: trailingMaxW),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        if (trailingText != null && trailingText!.isNotEmpty)
                          Flexible(
                            child: Text(
                              trailingText!,
                              key: trailingKey,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              textAlign: TextAlign.end,
                              style: TextStyle(
                                color: trailingColor,
                                fontSize: 13,
                                fontWeight: isActiveState
                                    ? FontWeight.w600
                                    : FontWeight.w400,
                                fontFeatures: const [
                                  FontFeature.tabularFigures(),
                                ],
                              ),
                            ),
                          ),
                        if (showChevron) ...[
                          if (trailingText != null && trailingText!.isNotEmpty)
                            const SizedBox(width: 4),
                          Text(
                            '›',
                            style: TextStyle(
                              color: palette.iconMuted.withValues(alpha: 0.85),
                              fontSize: 18,
                              fontWeight: FontWeight.w400,
                              height: 1.0,
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                ],
              ],
            );
          },
        ),
      ),
    );

    if (onTap == null) return rowContent;
    return Semantics(
      button: true,
      label: title,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: onTap,
          splashColor: palette.ink.withValues(alpha: 0.08),
          highlightColor: palette.ink.withValues(alpha: 0.05),
          child: rowContent,
        ),
      ),
    );
  }
}

/// Unified L1 etched text field / read-only block (Element 10).
///
/// Switches bottom rule from `0.8px palette.hairline` to `1.5px palette.accent`
/// on focus, with zero box chrome and zero animations.
class BraunEtchedField extends StatefulWidget {
  const BraunEtchedField({
    super.key,
    required this.palette,
    this.label,
    this.trailingActionLabel,
    this.onTrailingAction,
    this.controller,
    this.initialValue,
    this.hintText,
    this.readOnly = false,
    this.readOnlyText,
    this.maxLines = 1,
    this.minLines,
    this.monospace = false,
    this.showLeadingBar = false,
    this.keyboardType,
    this.onChanged,
    this.onSubmitted,
    this.focusNode,
    this.textInputAction,
    this.maxLength,
    this.fieldKey,
  });

  final MorandiPalette palette;
  final String? label;
  final String? trailingActionLabel;
  final VoidCallback? onTrailingAction;
  final TextEditingController? controller;
  final String? initialValue;
  final String? hintText;
  final bool readOnly;
  final String? readOnlyText;
  final int? maxLines;
  final int? minLines;
  final bool monospace;
  final bool showLeadingBar;
  final TextInputType? keyboardType;
  final ValueChanged<String>? onChanged;
  final ValueChanged<String>? onSubmitted;
  final FocusNode? focusNode;
  final TextInputAction? textInputAction;
  final int? maxLength;
  final Key? fieldKey;

  @override
  State<BraunEtchedField> createState() => _BraunEtchedFieldState();
}

class _BraunEtchedFieldState extends State<BraunEtchedField> {
  FocusNode? _ownedFocusNode;
  bool _focused = false;

  FocusNode get _focusNode =>
      widget.focusNode ?? (_ownedFocusNode ??= FocusNode());

  @override
  void initState() {
    super.initState();
    _focused = _focusNode.hasFocus;
    _focusNode.addListener(_handleFocusChange);
  }

  @override
  void didUpdateWidget(BraunEtchedField oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.focusNode != widget.focusNode) {
      final oldNode = oldWidget.focusNode ?? _ownedFocusNode;
      oldNode?.removeListener(_handleFocusChange);
      if (widget.focusNode != null) {
        _ownedFocusNode?.dispose();
        _ownedFocusNode = null;
      }
      _focused = _focusNode.hasFocus;
      _focusNode.addListener(_handleFocusChange);
    }
  }

  @override
  void dispose() {
    final active = widget.focusNode ?? _ownedFocusNode;
    active?.removeListener(_handleFocusChange);
    _ownedFocusNode?.dispose();
    super.dispose();
  }

  void _handleFocusChange() {
    final nowFocused = _focusNode.hasFocus;
    if (nowFocused != _focused) {
      setState(() => _focused = nowFocused);
    }
  }

  @override
  Widget build(BuildContext context) {
    final pal = widget.palette;
    final textStyle = TextStyle(
      color: pal.ink,
      fontSize: widget.monospace ? 13.5 : 15.5,
      fontWeight: FontWeight.w400,
      height: 1.48,
      fontFamily: widget.monospace ? 'monospace' : null,
      fontFeatures: widget.monospace
          ? const [FontFeature.tabularFigures()]
          : null,
    );
    final hintStyle = textStyle.copyWith(color: pal.iconMuted);
    final borderColor = _focused && !widget.readOnly
        ? pal.accent
        : pal.hairline;
    final borderWidth = _focused && !widget.readOnly ? 1.5 : 0.8;

    Widget content;
    if (widget.readOnly && widget.controller == null) {
      final display = widget.readOnlyText ?? widget.initialValue ?? '';
      content = Padding(
        padding: const EdgeInsets.symmetric(vertical: 10),
        child: Text(
          display.isEmpty ? (widget.hintText ?? '') : display,
          style: display.isEmpty ? hintStyle : textStyle,
        ),
      );
    } else {
      content = TextFormField(
        key: widget.fieldKey,
        controller: widget.controller,
        initialValue: widget.controller == null ? widget.initialValue : null,
        focusNode: _focusNode,
        readOnly: widget.readOnly,
        maxLines: widget.maxLines,
        minLines: widget.minLines,
        maxLength: widget.maxLength,
        keyboardType: widget.keyboardType,
        textInputAction: widget.textInputAction,
        onChanged: widget.onChanged,
        onFieldSubmitted: widget.onSubmitted,
        style: textStyle,
        cursorColor: pal.accent,
        decoration: InputDecoration(
          isDense: true,
          contentPadding: const EdgeInsets.symmetric(vertical: 10),
          hintText: widget.hintText,
          hintStyle: hintStyle,
          border: InputBorder.none,
          enabledBorder: InputBorder.none,
          focusedBorder: InputBorder.none,
          disabledBorder: InputBorder.none,
          counterStyle: TextStyle(color: pal.iconMuted, fontSize: 11),
        ),
      );
    }

    if (widget.showLeadingBar) {
      content = IntrinsicHeight(
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Container(
              width: 2,
              margin: const EdgeInsets.symmetric(vertical: 8),
              decoration: BoxDecoration(
                color: _focused ? pal.accent : pal.accent.withValues(alpha: 0.48),
                borderRadius: BorderRadius.circular(1),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(child: content),
          ],
        ),
      );
    }

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (widget.label != null && widget.label!.isNotEmpty)
          BraunSectionLabel(
            palette: pal,
            label: widget.label!,
            trailingActionLabel: widget.trailingActionLabel,
            onTrailingAction: widget.onTrailingAction,
            padding: const EdgeInsets.only(top: 10, bottom: 2),
          ),
        Container(
          decoration: BoxDecoration(
            border: Border(
              bottom: BorderSide(color: borderColor, width: borderWidth),
            ),
          ),
          child: content,
        ),
      ],
    );
  }
}

/// Option descriptor for [BraunDetentBar].
@immutable
class BraunDetentOption<T> {
  const BraunDetentOption({
    required this.value,
    required this.label,
    this.key,
  });

  final T value;
  final String label;
  final Key? key;
}

/// Restrained single-layer mechanical detent segmented control (Element 10).
///
/// Uses a `0.8px` outer hairline frame and a single subtle translucent ink
/// fill (`alpha: 0.13`) on the active slot—no double borders or bottom bars.
class BraunDetentBar<T> extends StatelessWidget {
  const BraunDetentBar({
    super.key,
    required this.palette,
    required this.options,
    required this.selected,
    required this.onChanged,
    this.enabled = true,
    this.height = 40.0,
    this.borderless = false,
  }) : assert(options.length >= 2);

  final MorandiPalette palette;
  final List<BraunDetentOption<T>> options;
  final T selected;
  final ValueChanged<T>? onChanged;
  final bool enabled;
  final double height;
  final bool borderless;

  @override
  Widget build(BuildContext context) {
    final effectiveHeight = height < 40.0 ? 40.0 : height;
    final interactive = enabled && onChanged != null;
    if (borderless) {
      final trackColor = palette.isLight
          ? palette.ink.withValues(alpha: 0.06)
          : Colors.white.withValues(alpha: 0.055);
      return Container(
        height: effectiveHeight,
        padding: const EdgeInsets.all(2.5),
        decoration: BoxDecoration(
          color: trackColor,
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (var i = 0; i < options.length; i++)
              Expanded(
                child: _DetentSegment<T>(
                  palette: palette,
                  option: options[i],
                  isSelected: options[i].value == selected,
                  enabled: interactive,
                  borderless: true,
                  onTap: interactive
                      ? () {
                          if (options[i].value != selected) {
                            onChanged!(options[i].value);
                          }
                        }
                      : null,
                ),
              ),
          ],
        ),
      );
    }
    final borderColor = interactive
        ? palette.hairline
        : palette.hairline.withValues(alpha: 0.45);
    return Container(
      height: effectiveHeight,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: borderColor, width: 0.8),
      ),
      clipBehavior: Clip.antiAlias,
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (var i = 0; i < options.length; i++) ...[
            if (i > 0) Container(width: 0.8, color: borderColor),
            Expanded(
              child: _DetentSegment<T>(
                palette: palette,
                option: options[i],
                isSelected: options[i].value == selected,
                enabled: interactive,
                onTap: interactive
                    ? () {
                        if (options[i].value != selected) {
                          onChanged!(options[i].value);
                        }
                      }
                    : null,
              ),
            ),
          ],
        ],
      ),
    );
  }
}

class _DetentSegment<T> extends StatelessWidget {
  const _DetentSegment({
    required this.palette,
    required this.option,
    required this.isSelected,
    required this.enabled,
    required this.onTap,
    this.borderless = false,
  });

  final MorandiPalette palette;
  final BraunDetentOption<T> option;
  final bool isSelected;
  final bool enabled;
  final VoidCallback? onTap;
  final bool borderless;

  @override
  Widget build(BuildContext context) {
    final activeFill = borderless
        ? (palette.isLight
              ? Colors.white.withValues(alpha: enabled ? 0.86 : 0.45)
              : Colors.white.withValues(alpha: enabled ? 0.13 : 0.06))
        : (enabled
              ? palette.ink.withValues(alpha: 0.13)
              : palette.ink.withValues(alpha: 0.06));
    final fg = enabled
        ? (isSelected ? palette.ink : palette.iconMuted)
        : palette.iconMuted.withValues(alpha: 0.52);
    return Semantics(
      button: true,
      enabled: enabled,
      selected: isSelected,
      label: option.label,
      child: Material(
        key: option.key,
        color: isSelected ? activeFill : Colors.transparent,
        borderRadius: borderless ? BorderRadius.circular(8) : null,
        clipBehavior: borderless ? Clip.antiAlias : Clip.none,
        child: InkWell(
          onTap: onTap,
          borderRadius: borderless ? BorderRadius.circular(8) : null,
          splashColor: palette.ink.withValues(alpha: 0.08),
          highlightColor: palette.ink.withValues(alpha: 0.05),
          child: Center(
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 8),
              child: Text(
                option.label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: fg,
                  fontSize: 13,
                  fontWeight: isSelected ? FontWeight.w600 : FontWeight.w500,
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
