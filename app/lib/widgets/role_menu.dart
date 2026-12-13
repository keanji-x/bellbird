import 'package:material_ui/material_ui.dart';

import '../models/voice_models.dart';
import 'sheet_container.dart';

enum RoleAction { edit, duplicate, delete }

Future<RoleAction?> showRoleMenu(BuildContext context, VoiceItem voice) =>
    showModalBottomSheet<RoleAction>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (context) => SheetContainer(
        tint: voice.palette.surfaceFlat,
        title: voice.title,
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
                  Text(
                    voice.style!.designed ? '已锁定专属音色' : '已绑定参考声音',
                    style: TextStyle(color: voice.palette.accent, fontSize: 13),
                  ),
                ],
              ),
              const SizedBox(height: 6),
            ],
            Text(
              voice.style!.prompt.isEmpty ? '沿用原声' : voice.style!.prompt,
              style: const TextStyle(color: sheetMuted),
            ),
            const SizedBox(height: 16),
            for (final (action, label, icon) in [
              (RoleAction.edit, '编辑角色', Icons.edit_outlined),
              (RoleAction.duplicate, '复制为新角色', Icons.copy_rounded),
              (RoleAction.delete, '删除角色', Icons.delete_outline_rounded),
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
                  onTap: () => Navigator.pop(context, action),
                ),
              ),
            ],
          ],
        ),
      ),
    );

Future<bool> confirmRoleDeletion(
  BuildContext context,
  VoiceItem item,
  bool active,
) async => confirmRoleChange(
  context,
  item.palette.surfaceFlat,
  '删除「${item.title}」？',
  active ? '将切回「标准自然」。删除后无法恢复。' : '删除后无法恢复。',
  '删除',
);

Future<bool> confirmRoleChange(
  BuildContext context,
  Color tint,
  String title,
  String detail,
  String action,
) async =>
    await showModalBottomSheet<bool>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) => SheetContainer(
        tint: tint,
        title: title,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(detail, style: const TextStyle(color: sheetMuted)),
            const SizedBox(height: 22),
            FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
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
              onPressed: () => Navigator.pop(ctx, false),
              style: TextButton.styleFrom(foregroundColor: sheetInk),
              child: const Text('取消'),
            ),
          ],
        ),
      ),
    ) ??
    false;
