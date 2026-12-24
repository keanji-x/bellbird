import 'package:material_ui/material_ui.dart';

import 'braun_primitives.dart';
import 'morandi_palettes.dart';

const Color sheetBg = Color(0xFF16171F);
const Color sheetCardBg = Color(0x16FFFFFF);
const Color sheetInk = Color(0xFFF8F2F0);
const Color sheetMuted = Color(0xFFCCBEBC);

/// Legacy bottom sheet container kept for backward compatibility during Wave 6.
/// Will be removed once Wave 6C migrates all remaining callers to
/// [BraunSheetScaffold].
class SheetContainer extends StatelessWidget {
  const SheetContainer({
    super.key,
    required this.tint,
    required this.title,
    required this.child,
    this.action,
  });

  final String title;
  final Color tint;
  final Widget child;
  final Widget? action;

  @override
  Widget build(BuildContext context) {
    final bottomSafe = MediaQuery.of(context).padding.bottom;
    return Container(
      constraints: BoxConstraints(
        maxHeight: MediaQuery.sizeOf(context).height * .82,
      ),
      decoration: BoxDecoration(
        color: Color.lerp(sheetBg, tint, 0.50),
        borderRadius: const BorderRadius.vertical(top: Radius.circular(24)),
      ),
      padding: EdgeInsets.fromLTRB(20, 10, 20, bottomSafe + 20),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Center(
            child: Container(
              width: 36,
              height: 4,
              decoration: BoxDecoration(
                color: sheetInk.withValues(alpha: 0.16),
                borderRadius: BorderRadius.circular(2),
              ),
            ),
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: Text(
                  title,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    color: sheetInk,
                    fontSize: 18,
                    fontWeight: FontWeight.w700,
                    letterSpacing: -0.3,
                  ),
                ),
              ),
              ?action,
            ],
          ),
          const SizedBox(height: 14),
          Flexible(child: SingleChildScrollView(child: child)),
        ],
      ),
    );
  }
}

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
    this.headerExtra,
    this.onClose,
    this.closeButtonKey,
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
    this.contentPadding = const EdgeInsets.symmetric(horizontal: 20, vertical: 14),
  });

  final MorandiPalette palette;
  final String title;
  final Widget child;
  final Widget? headerExtra;
  final VoidCallback? onClose;
  final Key? closeButtonKey;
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
  final EdgeInsetsGeometry contentPadding;

  @override
  Widget build(BuildContext context) {
    final bottomSafe = MediaQuery.paddingOf(context).bottom;
    final hasFooter =
        primaryButtonLabel != null && primaryButtonLabel!.isNotEmpty;

    return Container(
      constraints: BoxConstraints(
        maxHeight: MediaQuery.sizeOf(context).height * maxHeightFactor,
      ),
      decoration: BoxDecoration(
        color: palette.sheetBackground,
        borderRadius: const BorderRadius.vertical(top: Radius.circular(24)),
        border: Border(
          top: BorderSide(color: palette.hairline, width: 0.8),
        ),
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
            padding: const EdgeInsets.fromLTRB(20, 2, 8, 8),
            decoration: BoxDecoration(
              border: Border(
                bottom: BorderSide(color: palette.hairline, width: 0.8),
              ),
            ),
            child: Row(
              children: [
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
                  const SizedBox(width: 8),
                  headerExtra!,
                ],
                Semantics(
                  button: true,
                  label: '关闭',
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
              decoration: BoxDecoration(
                border: Border(
                  top: BorderSide(color: palette.hairline, width: 0.8),
                ),
              ),
              child: BraunPrimaryButton(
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
