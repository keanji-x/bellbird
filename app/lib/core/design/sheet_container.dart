import 'package:material_ui/material_ui.dart';

const Color sheetBg = Color(0xFF16171F);
const Color sheetCardBg = Color(0x16FFFFFF);
const Color sheetInk = Color(0xFFF8F2F0);
const Color sheetMuted = Color(0xFFCCBEBC);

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
