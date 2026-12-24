import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';

enum RoleAction { edit, duplicate, exportAnchor, delete }

Color _destructiveColor(MorandiPalette palette) =>
    palette.isLight ? const Color(0xFFB33A2E) : const Color(0xFFF5B9AD);

Future<RoleAction?> showRoleMenu(
  BuildContext context,
  VoiceItem voice, {
  AppLanguageController? languageController,
}) => showModalBottomSheet<RoleAction>(
  context: context,
  isScrollControlled: true,
  useSafeArea: true,
  backgroundColor: Colors.transparent,
  builder: (ctx) {
    Widget buildBody(BuildContext bodyCtx) {
      final s = AppStrings.of(bodyCtx);
      final pal = voice.palette;
      final danger = _destructiveColor(pal);
      return BraunSheetScaffold(
        palette: pal,
        title: s.voiceTitle(voice),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (voice.style!.source.isNotEmpty) ...[
              Row(
                children: [
                  Icon(
                    Icons.graphic_eq_rounded,
                    size: 16,
                    color: pal.accent,
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      voice.style!.designed
                          ? s.roleLockedTimbre
                          : s.roleLinkedReference,
                      style: TextStyle(
                        color: pal.accent,
                        fontSize: 13,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
            ],
            Text(
              voice.style!.prompt.isEmpty
                  ? s.roleOriginalVoice
                  : voice.style!.prompt,
              style: TextStyle(
                color: pal.iconMuted,
                fontSize: 13.5,
                height: 1.45,
              ),
            ),
            const SizedBox(height: 14),
            Divider(height: 1, thickness: 0.8, color: pal.hairline),
            for (final (action, label, icon) in [
              (RoleAction.edit, s.roleActionEdit, Icons.edit_outlined),
              (
                RoleAction.duplicate,
                s.roleActionDuplicate,
                Icons.copy_rounded,
              ),
              if (voice.style!.source.isNotEmpty)
                (
                  RoleAction.exportAnchor,
                  s.roleActionExportAnchor,
                  Icons.ios_share_rounded,
                ),
              (
                RoleAction.delete,
                s.roleActionDelete,
                Icons.delete_outline_rounded,
              ),
            ])
              BraunEtchedRow(
                palette: pal,
                title: label,
                leading: Icon(
                  icon,
                  size: 19,
                  color: action == RoleAction.delete ? danger : pal.ink,
                ),
                showChevron: true,
                onTap: () => Navigator.pop(bodyCtx, action),
              ),
          ],
        ),
      );
    }

    if (languageController == null) return buildBody(ctx);
    return AppLanguageScope(
      controller: languageController,
      child: Builder(builder: buildBody),
    );
  },
);

Future<bool> confirmRoleDeletion(
  BuildContext context,
  VoiceItem item,
  bool active, {
  AppLanguageController? languageController,
}) async {
  final s = AppStrings.of(context);
  return confirmRoleChange(
    context,
    item.palette,
    s.deleteRoleConfirmTitle(s.voiceTitle(item)),
    s.deleteRoleConfirmDetail(active),
    s.deleteAction,
    languageController: languageController,
  );
}

Future<bool> confirmRoleChange(
  BuildContext context,
  MorandiPalette palette,
  String title,
  String detail,
  String action, {
  AppLanguageController? languageController,
}) async =>
    await showModalBottomSheet<bool>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) {
        Widget buildBody(BuildContext bodyCtx) {
          final s = AppStrings.of(bodyCtx);
          return BraunSheetScaffold(
            palette: palette,
            title: title,
            primaryButtonLabel: action,
            onPrimaryPressed: () => Navigator.pop(bodyCtx, true),
            secondaryLinkLabel: s.cancelAction,
            onSecondaryLink: () => Navigator.pop(bodyCtx, false),
            child: Text(
              detail,
              style: TextStyle(
                color: palette.iconMuted,
                fontSize: 14,
                height: 1.48,
              ),
            ),
          );
        }

        if (languageController == null) return buildBody(ctx);
        return AppLanguageScope(
          controller: languageController,
          child: Builder(builder: buildBody),
        );
      },
    ) ??
    false;
