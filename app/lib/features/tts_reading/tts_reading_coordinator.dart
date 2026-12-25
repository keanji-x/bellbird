import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/platform/voice_models.dart';
import '../models/model_info_sheet.dart';
import '../voice_studio/role_api.dart';
import '../voice_studio/role_editor.dart';
import '../voice_studio/role_menu.dart';
import 'excerpt_editor_sheet.dart';
import 'home_playback_controller.dart';
import 'reading_language_picker_sheet.dart';
import 'voice_list_sheet.dart';

/// Coordinates TTS reading sheets and voice-studio role management flows
/// outside the top-level shell.
class TtsReadingFlowCoordinator {
  TtsReadingFlowCoordinator({
    required this.controller,
    required this.bridge,
    required this.roleApi,
    required this.isMounted,
    required this.getContext,
    required this.getLanguageController,
    required this.onSwitchModel,
  });

  final HomePlaybackController controller;
  final VoicePlatformBridge bridge;
  final RoleApi? roleApi;
  final bool Function() isMounted;
  final BuildContext Function() getContext;
  final AppLanguageController Function() getLanguageController;
  final Future<void> Function() onSwitchModel;

  bool _disposed = false;
  bool _managingRole = false;

  bool get _alive => !_disposed && isMounted();

  void dispose() {
    _disposed = true;
  }

  Future<void> selectVoice(VoiceItem voice, {bool fromSheet = false}) async {
    final outcome = await controller.selectVoice(voice, fromSheet: fromSheet);
    if (outcome == VoiceSelectOutcome.failed && _alive) {
      final context = getContext();
      if (!context.mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(AppStrings.of(context).switchVoiceFailedSnack)),
      );
    }
  }

  Future<void> switchVoiceByDelta(int delta) async {
    final outcome = await controller.switchVoiceByDelta(delta);
    if (outcome == VoiceSelectOutcome.failed && _alive) {
      final context = getContext();
      if (!context.mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(AppStrings.of(context).switchVoiceFailedSnack)),
      );
    }
  }

  Future<void> openVoiceSheet() async {
    await controller.voiceLoad;
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    final catalog = controller.catalog;
    bool create = false;
    VoiceItem? manage;
    await showVoiceListSheet(
      context: getContext(),
      voices: controller.voices,
      playback: controller.playback,
      onTap: (voice) => selectVoice(voice, fromSheet: true),
      onCreate: catalog == null
          ? null
          : () {
              create = true;
              Navigator.pop(getContext());
            },
      onManage: (voice) {
        manage = voice;
        Navigator.pop(getContext());
      },
      languageController: getLanguageController(),
    );
    if (!_alive || catalog == null || (!create && manage == null)) return;
    await manageRole(manage);
  }

  Future<void> manageRole(VoiceItem? voice) async {
    if (_managingRole ||
        !_alive ||
        ModalRoute.of(getContext())?.isCurrent != true) {
      return;
    }
    final api = roleApi;
    final catalog = controller.catalog;
    if (api == null || catalog == null) return;
    _managingRole = true;
    try {
      final langController = getLanguageController();
      final action = voice == null
          ? RoleAction.edit
          : await showRoleMenu(
              getContext(),
              voice,
              languageController: langController,
            );
      if (!_alive || action == null) return;
      final deleting = action == RoleAction.delete;
      if (deleting &&
          !await confirmRoleDeletion(
            getContext(),
            voice!,
            voice.voiceId == controller.currentVoice.voiceId,
            languageController: langController,
          )) {
        return;
      }
      if (!_alive) return;
      if (controller.phase.active) await controller.stopPreview();
      if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
      try {
        if (action == RoleAction.exportAnchor) {
          await exportRoleAnchor(api, voice!);
          return;
        }
        if (deleting) {
          await api.delete(voice!.voiceId);
        } else {
          final saved = await showModalBottomSheet<bool>(
            context: getContext(),
            backgroundColor: Colors.transparent,
            isScrollControlled: true,
            useSafeArea: true,
            isDismissible: false,
            enableDrag: false,
            builder: (_) => AppLanguageScope(
              controller: langController,
              child: RoleEditor(
                api: api,
                bridge: bridge,
                palette: voice?.palette ?? controller.currentVoice.palette,
                catalog: catalog,
                initial: voice,
                copy: action == RoleAction.duplicate,
                sentence: controller.passage.lines[controller.activeLineIndex()],
              ),
            ),
          );
          if (saved != true) return;
        }
        final next = await api.load();
        if (!_alive) return;
        if (next == null || next.voices.isEmpty) {
          throw PlatformException(code: 'ROLE_UNAVAILABLE');
        }
        controller.applyCatalogAfterRoleChange(next);
      } on PlatformException {
        if (_alive) {
          final context = getContext();
          if (!context.mounted) return;
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text(AppStrings.of(context).updateRoleFailedSnack),
            ),
          );
        }
      } finally {
        await api.cleanup();
      }
    } finally {
      _managingRole = false;
    }
  }

  Future<void> exportRoleAnchor(RoleApi api, VoiceItem voice) async {
    final s = AppStrings.of(getContext());
    try {
      final exported = await api.exportAnchorWav(
        voice.style!.source,
        s.voiceTitle(voice),
      );
      if (_alive && exported) {
        final context = getContext();
        if (!context.mounted) return;
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text(s.exportAnchorSuccessSnack)));
      }
    } on PlatformException {
      if (_alive) {
        final context = getContext();
        if (!context.mounted) return;
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text(s.exportAnchorFailedSnack)));
      }
    }
  }

  void _removeRouteIfActive(ModalRoute<dynamic>? route) {
    if (route != null && route.isActive) {
      route.navigator?.removeRoute(route);
    }
  }

  void _scheduleRemoveRouteIfActive(ModalRoute<dynamic>? route) {
    if (route == null) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _removeRouteIfActive(route);
    });
  }

  void openReadingLanguageSheet() {
    if (!_alive) return;
    final supported = controller.capabilities.supportedLanguages;
    if (supported.isEmpty) return;
    final openGen = controller.engineStatus.engineGeneration;
    final openLangs = List<String>.unmodifiable(supported);
    ModalRoute<dynamic>? sheetRoute;
    var invalidated = false;
    var finished = false;
    void onModelChanged() {
      if (finished || invalidated) return;
      final genChanged = controller.engineStatus.engineGeneration != openGen;
      final langsChanged = !listEquals(
        controller.capabilities.supportedLanguages,
        openLangs,
      );
      if (genChanged || langsChanged) {
        invalidated = true;
        _removeRouteIfActive(sheetRoute);
      }
    }

    controller.addListener(onModelChanged);
    showReadingLanguagePickerSheet(
      context: getContext(),
      palette: controller.currentVoice.palette,
      supportedLanguages: openLangs,
      activeLanguageCode: controller.readingLanguage.activeCode,
      languageController: getLanguageController(),
      onSheetContext: (ctx) {
        final route = ModalRoute.of(ctx);
        sheetRoute = route;
        if (invalidated) _scheduleRemoveRouteIfActive(route);
      },
      onSelectLanguage: (code) => controller.selectReadingLanguage(code),
    ).whenComplete(() {
      finished = true;
      controller.removeListener(onModelChanged);
    });
  }

  void openExcerptSheet() {
    if (!_alive) return;
    final openGen = controller.engineStatus.engineGeneration;
    final openLangs = List<String>.unmodifiable(
      controller.capabilities.supportedLanguages,
    );
    final resolution = controller.readingLanguage;
    ModalRoute<dynamic>? excerptRoute;
    ModalRoute<dynamic>? pickerRoute;
    var invalidated = false;
    var finished = false;

    void onModelChanged() {
      if (finished || invalidated) return;
      final genChanged = controller.engineStatus.engineGeneration != openGen;
      final langsChanged = !listEquals(
        controller.capabilities.supportedLanguages,
        openLangs,
      );
      if (genChanged || langsChanged) {
        invalidated = true;
        _removeRouteIfActive(pickerRoute);
        _removeRouteIfActive(excerptRoute);
      }
    }

    controller.addListener(onModelChanged);
    showExcerptEditorSheet(
      context: getContext(),
      palette: controller.currentVoice.palette,
      currentPassage: controller.passage,
      languageController: getLanguageController(),
      supportedLanguages: openLangs,
      activeReadingLanguageCode: resolution.activeCode,
      fallbackFromLanguageCode: resolution.didFallback
          ? resolution.unsupportedLanguageCode
          : null,
      onSheetContext: (ctx) {
        final route = ModalRoute.of(ctx);
        excerptRoute = route;
        if (invalidated) _scheduleRemoveRouteIfActive(route);
      },
      onNestedLanguagePickerContext: (ctx) {
        final route = ModalRoute.of(ctx);
        pickerRoute = route;
        if (invalidated) _scheduleRemoveRouteIfActive(route);
      },
      onSelectReadingLanguage: (code) => controller.selectReadingLanguage(code),
      onSelectPassage: controller.selectPassage,
    ).whenComplete(() {
      finished = true;
      controller.removeListener(onModelChanged);
    });
  }

  Future<void> openModelInfoSheet() async {
    await controller.voiceLoad;
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    final switchModel = await showModelInfoSheet(
      context: getContext(),
      palette: controller.currentVoice.palette,
      voice: controller.currentVoice,
      engineStatus: controller.engineStatus,
      capabilities: controller.capabilities,
      languageController: getLanguageController(),
    );
    if (switchModel == true && _alive) {
      await onSwitchModel();
    }
  }
}
