import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import '../../core/design/sheet_container.dart';

enum RoleAction { edit, duplicate, exportAnchor, delete }

Future<RoleAction?> showRoleMenu(
  BuildContext context,
  VoiceItem voice, {
  AppLanguageController? languageController,
}) => showModalBottomSheet<RoleAction>(
  context: context,
  isScrollControlled: true,
  backgroundColor: Colors.transparent,
  builder: (ctx) {
    Widget buildBody(BuildContext bodyCtx) {
      final s = AppStrings.of(bodyCtx);
      return SheetContainer(
        tint: voice.palette.surfaceFlat,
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
                    size: 17,
                    color: voice.palette.accent,
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      voice.style!.designed
                          ? s.roleLockedTimbre
                          : s.roleLinkedReference,
                      style: TextStyle(
                        color: voice.palette.accent,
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
              style: const TextStyle(color: sheetMuted),
            ),
            const SizedBox(height: 16),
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
            ]) ...[
              Divider(height: 1, color: sheetInk.withValues(alpha: .1)),
              Material(
                color: Colors.transparent,
                child: ListTile(
                  contentPadding: EdgeInsets.zero,
                  leading: Icon(icon, size: 20),
                  textColor: action == RoleAction.delete
                      ? const Color(0xfff5b9ad)
                      : sheetInk,
                  iconColor: action == RoleAction.delete
                      ? const Color(0xfff5b9ad)
                      : sheetInk,
                  title: Text(label),
                  onTap: () => Navigator.pop(bodyCtx, action),
                ),
              ),
            ],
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
    item.palette.surfaceFlat,
    s.deleteRoleConfirmTitle(s.voiceTitle(item)),
    s.deleteRoleConfirmDetail(active),
    s.deleteAction,
    languageController: languageController,
  );
}

Future<bool> confirmRoleChange(
  BuildContext context,
  Color tint,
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
          return SheetContainer(
            tint: tint,
            title: title,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(detail, style: const TextStyle(color: sheetMuted)),
                const SizedBox(height: 22),
                FilledButton(
                  onPressed: () => Navigator.pop(bodyCtx, true),
                  style: FilledButton.styleFrom(
                    backgroundColor: const Color(0xfff5b9ad),
                    foregroundColor: const Color(0xff43221f),
                    minimumSize: const Size.fromHeight(48),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16),
                    ),
                  ),
                  child: Text(action),
                ),
                const SizedBox(height: 6),
                TextButton(
                  onPressed: () => Navigator.pop(bodyCtx, false),
                  style: TextButton.styleFrom(foregroundColor: sheetInk),
                  child: Text(s.cancelAction),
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
    ) ??
    false;
