import 'package:bellbird/features/tts_reading/home_playback_controller.dart';
import 'package:bellbird/features/voice_studio/role_editor_controller.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/core/platform/bellbird_channels.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

class _FailingSaveRoles extends FakeRoles {
  bool failSaveOnce = false;

  @override
  Future<void> save({
    String? id,
    required String name,
    required String prompt,
    required String source,
    required bool activate,
    bool designed = false,
  }) async {
    if (failSaveOnce) {
      failSaveOnce = false;
      throw PlatformException(code: 'SAVE_FAILED');
    }
    await super.save(
      id: id,
      name: name,
      prompt: prompt,
      source: source,
      activate: activate,
      designed: designed,
    );
  }
}

class _TrackingRoles extends FakeRoles {
  final List<int> releasedClipIds = [];
  int stopCalls = 0;
  int cancelCalls = 0;

  @override
  Future<void> release(ReferenceClip clip) async {
    releasedClipIds.add(clip.id);
    await super.release(clip);
  }

  @override
  Future<void> stop() async {
    stopCalls++;
    await super.stop();
  }

  @override
  Future<void> cancel() async {
    cancelCalls++;
    await super.cancel();
  }
}

void main() {
  final zhStrings = AppStrings.forLocale(const Locale('zh'));

  group('BellbirdChannels', () {
    test('exposes canonical channel names', () {
      expect(BellbirdChannels.tts, 'io.bellbird.tts/tts');
      expect(BellbirdChannels.previewEvents, 'io.bellbird.tts/preview_events');
      expect(BellbirdChannels.roleMedia, 'io.bellbird.tts/role_media');
      expect(
        BellbirdChannels.voiceRecordingEvents,
        'io.bellbird.tts/voice_recording_events',
      );
    });
  });

  group('sanitizeRolePrompt & RoleBacking', () {
    test('strips delimiters, control chars, and collapses whitespace', () {
      expect(sanitizeRolePrompt('  (沉稳)  <低沉>|温和\n\t（从容）\x07 '), '沉稳 低沉 温和 从容');
      expect(sanitizeRolePrompt('()（）<>| \t\n '), isEmpty);
    });

    test('truncates to 64 Unicode code points without splitting surrogates', () {
      final longAscii = 'a' * (RoleLimits.maxPromptChars + 10);
      expect(sanitizeRolePrompt(longAscii), 'a' * RoleLimits.maxPromptChars);

      final longCjk = '一' * (RoleLimits.maxPromptChars + 5);
      final cappedCjk = sanitizeRolePrompt(longCjk);
      expect(cappedCjk.runes.length, RoleLimits.maxPromptChars);
      expect(cappedCjk, '一' * RoleLimits.maxPromptChars);

      // Space landing on the 64th code-point boundary must be trimmed off.
      final spaceAtBoundary = '${'a' * (RoleLimits.maxPromptChars - 1)} b';
      expect(
        sanitizeRolePrompt(spaceAtBoundary),
        'a' * (RoleLimits.maxPromptChars - 1),
      );

      // Surrogate pair (😀 is 2 UTF-16 code units, 1 rune) at code-point 64
      // must be preserved intact rather than split into a lone high surrogate.
      final emojiAt64 = '${'a' * (RoleLimits.maxPromptChars - 1)}😀尾';
      final cappedEmoji = sanitizeRolePrompt(emojiAt64);
      expect(cappedEmoji.runes.length, RoleLimits.maxPromptChars);
      expect(cappedEmoji, '${'a' * (RoleLimits.maxPromptChars - 1)}😀');

      // Surrogate pair starting at code-point 65 must be excluded cleanly.
      final emojiAt65 = '${'a' * RoleLimits.maxPromptChars}😀';
      expect(sanitizeRolePrompt(emojiAt65), 'a' * RoleLimits.maxPromptChars);

      // U+FEFF (BOM / ZWNBSP) is NOT whitespace in Rust or Kotlin and must be
      // preserved; at code-point 64 it occupies the final slot and truncates 'b'.
      final feffAt64 = '${'a' * (RoleLimits.maxPromptChars - 1)}\uFEFFb';
      final cappedFeff = sanitizeRolePrompt(feffAt64);
      expect(cappedFeff.runes.length, RoleLimits.maxPromptChars);
      expect(cappedFeff, '${'a' * (RoleLimits.maxPromptChars - 1)}\uFEFF');
      expect(sanitizeRolePrompt('\uFEFFhello\uFEFF'), '\uFEFFhello\uFEFF');
    });

    test('BuiltinDefaultBacking invariants', () {
      final backing = RoleBacking.fromRaw(
        source: '   ',
        designed: false,
        prompt: '()  <> ',
      );
      expect(backing, const BuiltinDefaultBacking());
      expect(backing.effectiveDeliveryPrompt, isNull);
      expect(backing.anchoredVoiceId, isNull);
      expect(backing.isClonedAnchor, isFalse);
      expect(backing.isDesignedAnchor, isFalse);
      expect(backing.matchesBakedPrompt(''), isFalse);
      expect(backing.matchesBakedPrompt('warm'), isFalse);
    });

    test('TextOnlyStyleBacking invariants', () {
      final backing = RoleBacking.fromRaw(
        source: '',
        designed: true,
        prompt: '  (温柔)\n舒缓 ',
      );
      expect(backing, const TextOnlyStyleBacking('温柔 舒缓'));
      expect(backing.effectiveDeliveryPrompt, '温柔 舒缓');
      expect(backing.anchoredVoiceId, isNull);
      expect(backing.isClonedAnchor, isFalse);
      expect(backing.isDesignedAnchor, isFalse);
      expect(backing.matchesBakedPrompt('温柔 舒缓'), isFalse);
    });

    test('ClonedAnchorBacking invariants', () {
      final withPrompt = RoleBacking.fromRaw(
        source: ' custom_clone_1 ',
        designed: false,
        prompt: '  轻快  ',
      );
      expect(withPrompt, const ClonedAnchorBacking('custom_clone_1', '轻快'));
      expect(withPrompt.effectiveDeliveryPrompt, '轻快');
      expect(withPrompt.anchoredVoiceId, 'custom_clone_1');
      expect(withPrompt.isClonedAnchor, isTrue);
      expect(withPrompt.isDesignedAnchor, isFalse);
      expect(withPrompt.matchesBakedPrompt('轻快'), isFalse);

      final withoutPrompt = RoleBacking.fromRaw(
        source: 'custom_clone_2',
        designed: false,
        prompt: '   ',
      );
      expect(withoutPrompt, const ClonedAnchorBacking('custom_clone_2', null));
      expect(withoutPrompt.effectiveDeliveryPrompt, isNull);
      expect(withoutPrompt.anchoredVoiceId, 'custom_clone_2');
      expect(withoutPrompt.isClonedAnchor, isTrue);
    });

    test('DesignedAnchorBacking unconditionally suppresses delivery prompt', () {
      final backing = RoleBacking.fromRaw(
        source: ' custom_designed_7 ',
        designed: true,
        prompt: '  深夜电台<男声> ',
      );
      expect(
        backing,
        const DesignedAnchorBacking('custom_designed_7', '深夜电台 男声'),
      );
      expect(backing.effectiveDeliveryPrompt, isNull);
      expect(backing.anchoredVoiceId, 'custom_designed_7');
      expect(backing.isClonedAnchor, isFalse);
      expect(backing.isDesignedAnchor, isTrue);
      expect(backing.matchesBakedPrompt('深夜电台 男声'), isTrue);
      expect(backing.matchesBakedPrompt('另一段描述'), isFalse);

      const emptyBaked = DesignedAnchorBacking('custom_designed_8', '');
      expect(emptyBaked.matchesBakedPrompt(''), isFalse);
    });

    test('VoiceStyle.backing and VoiceItem.roleBacking delegate cleanly', () {
      const plainVoice = VoiceItem(
        voiceId: 'speaker_1',
        rawDisplayName: 'Speaker 1',
        title: 'Speaker 1',
        genre: '',
        languageTag: 'zh-CN',
        previewText: '',
        palette: MorandiPalette.defaultSurface,
      );
      expect(plainVoice.roleBacking, isNull);

      const styledVoice = VoiceItem(
        voiceId: 'role_d',
        rawDisplayName: '夜航',
        title: '夜航',
        genre: '',
        languageTag: 'zh-CN',
        previewText: '',
        palette: MorandiPalette.defaultSurface,
        style: VoiceStyle(
          prompt: '低沉温和',
          source: 'custom_d1',
          custom: true,
          designed: true,
        ),
      );
      expect(
        styledVoice.style!.backing,
        const DesignedAnchorBacking('custom_d1', '低沉温和'),
      );
      expect(styledVoice.roleBacking, styledVoice.style!.backing);
    });
  });

  group('HomePlaybackController', () {
    test('hydrates missing-model state cleanly', () async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false, error: 'missing'),
      );
      final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
      addTearDown(ctrl.dispose);

      await ctrl.voiceLoad;

      expect(ctrl.loading, isFalse);
      expect(ctrl.missingModel, isTrue);
      expect(ctrl.voicesUnavailable, isFalse);
      expect(ctrl.voices, isEmpty);
      expect(ctrl.currentVoice.isPlaceholder, isTrue);
      expect(ctrl.modelGuideInfo, isNotNull);
    });

    test('preview controlPrompt semantics match plain, designed, cloned, and text-only roles', () async {
      // Plain engine voice (style == null) -> controlPrompt == null.
      final plainBridge = FakeVoicePlatformBridge(
        voices: FakeVoicePlatformBridge.sampleSpeakers(),
        engineStatus: const EngineStatus(
          ready: true,
          supportsStyleControl: false,
          htpActive: true,
        ),
      );
      final plainCtrl = HomePlaybackController(
        bridge: plainBridge,
        roleApi: null,
      );
      addTearDown(plainCtrl.dispose);
      await plainCtrl.voiceLoad;
      await plainCtrl.startPreview(startProgress: 0);
      expect(plainBridge.lastPrompt, isNull);
      expect(plainBridge.lastPreviewVoiceId, 'speaker_warm');

      // Role catalog containing designed, cloned, and text-only entries.
      final roles = FakeRoles()
        ..items.addAll([
          {
            'id': 'designed_role',
            'displayName': '设计角色',
            'controlPrompt': '温暖沙哑',
            'sourceId': 'custom_design_9',
            'sourceIsDesigned': true,
            'isCustom': true,
          },
          {
            'id': 'cloned_role',
            'displayName': '克隆角色',
            'controlPrompt': '语速轻快',
            'sourceId': 'custom_clone_3',
            'sourceIsDesigned': false,
            'isCustom': true,
          },
        ])
        ..active = 'designed_role';
      final roleBridge = FakeVoicePlatformBridge(autoPlay: false);
      final roleCtrl = HomePlaybackController(bridge: roleBridge, roleApi: roles);
      addTearDown(roleCtrl.dispose);
      await roleCtrl.voiceLoad;

      await roleCtrl.startPreview(startProgress: 0);
      expect(roleBridge.lastPreviewVoiceId, 'custom_design_9');
      expect(roleBridge.lastPrompt, '');

      final cloned = roleCtrl.voices.firstWhere((v) => v.voiceId == 'cloned_role');
      await roleCtrl.selectVoice(cloned);
      await roleCtrl.startPreview(startProgress: 0);
      expect(roleBridge.lastPreviewVoiceId, 'custom_clone_3');
      expect(roleBridge.lastPrompt, '语速轻快');

      final textOnly = roleCtrl.voices.firstWhere((v) => v.voiceId == 'brisk');
      await roleCtrl.selectVoice(textOnly);
      await roleCtrl.startPreview(startProgress: 0);
      expect(roleBridge.lastPreviewVoiceId, 'base_speaker');
      expect(roleBridge.lastPrompt, '语速偏快，自然流畅');
    });

    test('handles playback events, scrub lifecycle, and language passage sync', () async {
      final bridge = FakeVoicePlatformBridge(
        autoPlay: false,
        voices: FakeVoicePlatformBridge.sampleSpeakers(),
        engineStatus: const EngineStatus(
          ready: true,
          supportsStyleControl: false,
          htpActive: true,
        ),
      );
      final lang = AppLanguageController(AppLanguage.zh);
      addTearDown(lang.dispose);
      final ctrl = HomePlaybackController(
        bridge: bridge,
        roleApi: null,
        languageController: lang,
      );
      addTearDown(ctrl.dispose);

      await ctrl.voiceLoad;
      ctrl.syncDefaultPassageForLocale('zh', notify: false);
      await ctrl.startPreview(startProgress: 0.25);
      expect(ctrl.phase, PreviewPhase.generating);

      bridge.controller.add(
        PreviewPlaybackEvent(
          requestId: ctrl.requestId,
          playing: true,
          progress: 0.5,
          elapsedMs: 3000,
          totalMs: 6000,
          completed: false,
          amplitude: 0.42,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.phase, PreviewPhase.playing);
      expect(ctrl.progress, 0.5);
      expect(ctrl.totalSeconds, 6);
      expect(ctrl.amplitude, closeTo(0.42, 0.001));

      ctrl.updateScrub(0.8);
      expect(ctrl.scrubProgress, 0.8);
      ctrl.cancelScrub();
      expect(ctrl.scrubProgress, isNull);

      bridge.controller.add(
        PreviewPlaybackEvent(
          requestId: ctrl.requestId,
          playing: false,
          progress: 1.0,
          elapsedMs: 6000,
          totalMs: 6000,
          completed: true,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.phase, PreviewPhase.ready);
      expect(ctrl.progress, 0.0);

      ctrl.syncDefaultPassageForLocale('es');
      expect(ctrl.passage.languageCode, 'es');
    });

    test('dispose cancels timers and stops active preview', () async {
      final bridge = FakeVoicePlatformBridge(
        autoPlay: false,
        voices: FakeVoicePlatformBridge.sampleSpeakers(),
        engineStatus: const EngineStatus(
          ready: true,
          supportsStyleControl: false,
        ),
      );
      final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
      await ctrl.voiceLoad;
      await ctrl.startPreview(startProgress: 0);
      final stopsBefore = bridge.stopCount;

      ctrl.dispose();
      await Future<void>.delayed(Duration.zero);
      expect(bridge.stopCount, greaterThan(stopsBefore));
    });
  });

  group('RoleEditorController', () {
    test('transitions draftBacking through record, trim, import, and detach', () async {
      final roles = _TrackingRoles();
      final catalog = await roles.load();
      final bridge = FakeVoicePlatformBridge(autoPlay: false);
      final ctrl = RoleEditorController(
        api: roles,
        bridge: bridge,
        catalog: catalog,
        sentence: '测试句子',
      );
      addTearDown(ctrl.dispose);

      expect(ctrl.draftBacking, const BuiltinDefaultBacking());
      expect(ctrl.hasReferenceMedia, isFalse);

      final clip1 = ReferenceClip(1, 'rec.wav', 3000, const [0.5], isRecording: true);
      final region1 = VoiceRegion(clip1, 0, 3000);
      ctrl.applyRecordedVoice('custom_rec_1', region1);
      expect(ctrl.draftBacking, const ClonedAnchorBacking('custom_rec_1', null));
      expect(ctrl.hasReferenceMedia, isTrue);
      expect(ctrl.dirty, isTrue);

      final clip2 = ReferenceClip(2, 'trim.wav', 4000, const [0.6]);
      final region2 = VoiceRegion(clip2, 500, 3500);
      await ctrl.applyTrimmedVoice(region2, 'custom_trim_2', releasePrevious: true);
      expect(ctrl.source, 'custom_trim_2');
      expect(roles.releasedClipIds, contains(1));

      await ctrl.applyImportedAnchor('custom_imp_3', displayName: '导入角色');
      expect(ctrl.source, 'custom_imp_3');
      expect(ctrl.nameText, '导入角色');
      expect(ctrl.region, isNull);
      expect(roles.releasedClipIds, contains(2));

      ctrl.markChanged(prompt: ' 温柔(坚定) ');
      await ctrl.detachReference();
      expect(ctrl.draftBacking, const TextOnlyStyleBacking('温柔 坚定'));
      expect(ctrl.hasReferenceMedia, isFalse);
      expect(ctrl.source, isEmpty);
    });

    test('validates prompt, name length, duplicates, and role cap', () async {
      final roles = FakeRoles();
      final catalog = await roles.load();
      final bridge = FakeVoicePlatformBridge(autoPlay: false);
      final ctrl = RoleEditorController(
        api: roles,
        bridge: bridge,
        catalog: catalog,
        sentence: '试听句',
      );
      addTearDown(ctrl.dispose);

      ctrl.markChanged(prompt: '()<>|');
      expect(ctrl.validationError(zhStrings), zhStrings.roleValidationInvalidPrompt);

      ctrl.markChanged(name: '名' * (RoleLimits.maxNameChars + 1), prompt: '温柔');
      expect(ctrl.validationError(zhStrings), zhStrings.roleValidationNameTooLong);

      ctrl.markChanged(name: '有效名称', prompt: '字' * (RoleLimits.maxPromptChars + 1));
      expect(ctrl.validationError(zhStrings), zhStrings.roleValidationPromptTooLong);

      ctrl.markChanged(name: '初晴', prompt: '温柔');
      expect(ctrl.validationError(zhStrings), zhStrings.roleValidationDuplicateName);

      ctrl.markChanged(name: '全新角色', prompt: '温柔');
      expect(ctrl.validationError(zhStrings), isNull);
      expect(ctrl.canSave(zhStrings), isTrue);

      for (var i = 0; i < RoleLimits.maxCustomRoles; i++) {
        roles.items.add({
          'id': 'extra_$i',
          'displayName': '角色$i',
          'controlPrompt': '温柔',
          'isCustom': true,
        });
      }
      final fullCatalog = await roles.load();
      final cappedCtrl = RoleEditorController(
        api: roles,
        bridge: bridge,
        catalog: fullCatalog,
        sentence: '试听句',
      );
      addTearDown(cappedCtrl.dispose);
      cappedCtrl.markChanged(name: '超出上限', prompt: '温柔');
      expect(
        cappedCtrl.validationError(zhStrings),
        zhStrings.roleValidationMaxRoles,
      );
    });

    test('listen and save reuse designed anchor without redundant design calls', () async {
      final roles = _FailingSaveRoles()..failSaveOnce = true;
      final catalog = await roles.load();
      final bridge = FakeVoicePlatformBridge(autoPlay: false);
      final ctrl = RoleEditorController(
        api: roles,
        bridge: bridge,
        catalog: catalog,
        sentence: '你好世界',
      );
      addTearDown(ctrl.dispose);

      ctrl.markChanged(name: '新主播', prompt: '深夜 低沉');
      await ctrl.listen();
      expect(bridge.lastVoiceDesign, isTrue);
      expect(bridge.lastPreviewVoiceId, 'base_speaker');
      expect(bridge.lastPrompt, '深夜 低沉');

      // First save calls design() and caches the DesignedAnchorBacking even when save() fails.
      expect(await ctrl.save(zhStrings), isFalse);
      expect(ctrl.error, RoleEditorError.saveFailed);
      expect(roles.designedCalls.length, 1);
      expect(ctrl.hasMatchingDesignedAnchor, isTrue);

      // Listen now plays the cached designed anchor with controlPrompt == ''.
      await ctrl.listen();
      expect(bridge.lastVoiceDesign, isFalse);
      expect(bridge.lastPreviewVoiceId, 'custom_designed_1');
      expect(bridge.lastPrompt, '');

      // Retry save reuses the cached designed anchor without calling design() again.
      expect(await ctrl.save(zhStrings), isTrue);
      expect(roles.designedCalls.length, 1);
      expect(
        roles.items.lastWhere((e) => e['displayName'] == '新主播')['sourceIsDesigned'],
        isTrue,
      );
    });

    test('handleAppPaused and dispose clean up active preview and clip', () async {
      final roles = _TrackingRoles();
      final catalog = await roles.load();
      final bridge = FakeVoicePlatformBridge(autoPlay: false);
      final ctrl = RoleEditorController(
        api: roles,
        bridge: bridge,
        catalog: catalog,
        sentence: '测试',
      );

      final clip = ReferenceClip(42, 'clip.wav', 2000, const [0.4]);
      ctrl.applyRecordedVoice('custom_r42', VoiceRegion(clip, 0, 2000));
      await ctrl.listen();
      ctrl.handleAppPaused();
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.phase, PreviewPhase.ready);

      ctrl.dispose();
      await Future<void>.delayed(Duration.zero);
      expect(roles.releasedClipIds, contains(42));
    });
  });
}
