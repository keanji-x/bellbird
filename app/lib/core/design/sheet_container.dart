import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import 'braun_primitives.dart';
import 'morandi_palettes.dart';

/// Unified bottom-sheet scaffold (Element 3) for all 12 Bellbird sheets.
///
/// Adapts seamlessly to dark anodized-aluminum and light Braun-ceramic shells,
/// enforces a single-row header with a `44×44` close target, and pins an
/// optional [BraunPrimaryButton] (plus secondary text link) to the footer.
class BraunSheetScaffold extends StatelessWidget {
  const BraunSheetScaffold({
    super.key,
    required this.palette,
    required this.title,
    required this.child,
    this.leading,
    this.headerExtra,
    this.onClose,
    this.closeButtonKey,
    this.footer,
    this.primaryButtonLabel,
    this.onPrimaryPressed,
    this.primaryEnabled = true,
    this.primaryBusy = false,
    this.primaryButtonKey,
    this.secondaryLinkLabel,
    this.onSecondaryLink,
    this.secondaryLinkKey,
    this.maxHeightFactor = 0.86,
    this.scrollable = true,
    this.showDividers = true,
    this.contentPadding = const EdgeInsets.symmetric(horizontal: 20, vertical: 14),
  });

  final MorandiPalette palette;
  final String title;
  final Widget child;
  final Widget? leading;
  final Widget? headerExtra;
  final VoidCallback? onClose;
  final Key? closeButtonKey;
  final Widget? footer;
  final String? primaryButtonLabel;
  final VoidCallback? onPrimaryPressed;
  final bool primaryEnabled;
  final bool primaryBusy;
  final Key? primaryButtonKey;
  final String? secondaryLinkLabel;
  final VoidCallback? onSecondaryLink;
  final Key? secondaryLinkKey;
  final double maxHeightFactor;
  final bool scrollable;
  final bool showDividers;
  final EdgeInsetsGeometry contentPadding;

  @override
  Widget build(BuildContext context) {
    final bottomSafe = MediaQuery.paddingOf(context).bottom;
    final hasFooter =
        footer != null ||
        (primaryButtonLabel != null && primaryButtonLabel!.isNotEmpty);

    return Container(
      constraints: BoxConstraints(
        maxHeight: MediaQuery.sizeOf(context).height * maxHeightFactor,
      ),
      decoration: BoxDecoration(
        color: palette.sheetBackground,
        borderRadius: const BorderRadius.vertical(top: Radius.circular(24)),
        border: showDividers
            ? Border(top: BorderSide(color: palette.hairline, width: 0.8))
            : null,
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const SizedBox(height: 10),
          Center(
            child: Container(
              width: 32,
              height: 3,
              decoration: BoxDecoration(
                color: palette.ink.withValues(alpha: 0.22),
                borderRadius: BorderRadius.circular(1.5),
              ),
            ),
          ),
          const SizedBox(height: 8),
          Container(
            padding: EdgeInsets.fromLTRB(leading != null ? 8 : 20, 2, 10, 8),
            decoration: showDividers
                ? BoxDecoration(
                    border: Border(
                      bottom: BorderSide(color: palette.hairline, width: 0.8),
                    ),
                  )
                : null,
            child: Row(
              children: [
                if (leading != null) ...[
                  leading!,
                  const SizedBox(width: 2),
                ],
                Expanded(
                  child: Text(
                    title,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: palette.ink,
                      fontSize: 18,
                      fontWeight: FontWeight.w700,
                      letterSpacing: -0.3,
                    ),
                  ),
                ),
                if (headerExtra != null) ...[
                  const SizedBox(width: 4),
                  headerExtra!,
                ],
                Semantics(
                  button: true,
                  label: AppStrings.of(context).closeTooltip,
                  child: SizedBox(
                    width: 44,
                    height: 44,
                    child: Material(
                      color: Colors.transparent,
                      child: InkWell(
                        key: closeButtonKey,
                        borderRadius: BorderRadius.circular(22),
                        splashColor: palette.ink.withValues(alpha: 0.08),
                        highlightColor: palette.ink.withValues(alpha: 0.05),
                        onTap: onClose ?? () => Navigator.of(context).maybePop(),
                        child: Center(
                          child: Icon(
                            Icons.close_rounded,
                            size: 20,
                            color: palette.iconMuted,
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
          Flexible(
            child: scrollable
                ? SingleChildScrollView(padding: contentPadding, child: child)
                : Padding(padding: contentPadding, child: child),
          ),
          if (hasFooter)
            Container(
              padding: EdgeInsets.fromLTRB(20, 12, 20, bottomSafe + 16),
              decoration: showDividers
                  ? BoxDecoration(
                      border: Border(
                        top: BorderSide(color: palette.hairline, width: 0.8),
                      ),
                    )
                  : null,
              child:
                  footer ??
                  BraunPrimaryButton(
                    palette: palette,
                    label: primaryButtonLabel!,
                    onPressed: onPrimaryPressed,
                    enabled: primaryEnabled,
                    busy: primaryBusy,
                    buttonKey: primaryButtonKey,
                    secondaryLinkLabel: secondaryLinkLabel,
                    onSecondaryLink: onSecondaryLink,
                    secondaryLinkKey: secondaryLinkKey,
                  ),
            )
          else
            SizedBox(height: bottomSafe + 16),
        ],
      ),
    );
  }
}
