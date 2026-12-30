import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/capabilities/model_capabilities.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/features/models/model_info_sheet.dart';
import 'package:bellbird/features/tts_reading/player_controls.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

VoiceItem _mingSingleVoice() => VoiceItem.fromJson(const {
  'voice_id': 'lingxiaorou',
  'display_name': '灵小柔',
  'language_tag': 'zh-CN',
});

class _SingleVoiceRoles extends FakeRoles {
  _SingleVoiceRoles() {
    active = 'natural';
    items
      ..clear()
      ..add({
        'id': 'natural',
        'displayName': '标准自然',
        'controlPrompt': '',
        'isCustom': false,
      });
  }
}

void main() {
  setUp(ModelCatalog.resetActiveForTest);

  group('EngineStatus & ModelCapabilities', () {
    test('EngineStatus parses modality safely and preserves fields in withAcceleration', () {
      expect(EngineStatus.fromMap({'ready': true}).modality, 'tts');
      expect(
        EngineStatus.fromMap({'ready': true, 'modality': 'unknown'}).modality,
        'tts',
      );
      expect(
        EngineStatus.fromMap({'ready': true, 'modality': '  MUSIC '}).modality,
        'music',
      );
      expect(
        EngineStatus.fromMap({'ready': true, 'modality': 42}).modality,
        'tts',
      );

      final musicStatus = EngineStatus.fromMap(const {
        'ready': true,
        'modelName': 'ace_flash.bbpack',
        'modelSourceKey': 'private_files',
        'supportsStyleControl': false,
        'supportsVoiceCloning': false,
        'modality': 'music',
      });
      final updated = musicStatus.withAcceleration(true);
      expect(updated.htpActive, isTrue);
      expect(updated.modality, 'music');
      expect(updated.supportsStyleControl, isFalse);
      expect(updated.supportsVoiceCloning, isFalse);

      final ttsStatus = const EngineStatus(
        ready: true,
        modelName: 'voxcpm2.qtts',
        supportsStyleControl: true,
        supportsVoiceCloning: true,
        modality: 'tts',
      ).withAcceleration(false);
      expect(ttsStatus.htpActive, isFalse);
      expect(ttsStatus.modality, 'tts');
      expect(ttsStatus.supportsStyleControl, isTrue);
      expect(ttsStatus.supportsVoiceCloning, isTrue);
    });

    test('ModelCapabilities.resolve handles VoxCPM2, cloning-only, Ming, music, and unready', () {
      final voxcpm2 = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: true,
          modality: 'tts',
          supportsStyleControl: true,
          supportsVoiceCloning: true,
        ),
        voiceCount: 5,
      );
      expect(voxcpm2.modality, ModelModality.tts);
      expect(voxcpm2.supportsVoiceSwitching, isTrue);
      expect(voxcpm2.supportsVoiceCloning, isTrue);
      expect(voxcpm2.supportsStyleControl, isTrue);
      expect(voxcpm2.roleCatalogAvailable, isTrue);
      expect(voxcpm2.canCreateRole, isTrue);
      expect(voxcpm2.hasVoiceListAction, isTrue);
      expect(voxcpm2.systemTtsEligible, isTrue);
      expect(voxcpm2.benchmarkKind, BenchmarkKind.ttsRtf);

      // Single-voice with both cloning+style and live role catalog.
      final voxcpm2Single = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: true,
          modality: 'tts',
          supportsStyleControl: true,
          supportsVoiceCloning: true,
        ),
        voiceCount: 1,
        roleCatalogAvailable: true,
      );
      expect(voxcpm2Single.supportsVoiceSwitching, isFalse);
      expect(voxcpm2Single.roleCatalogAvailable, isTrue);
      expect(voxcpm2Single.canCreateRole, isTrue);
      expect(voxcpm2Single.hasVoiceListAction, isTrue);

      // Single-voice cloning-only WITHOUT live role catalog must stay read-only.
      final cloningNoCatalog = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: true,
          modality: 'tts',
          supportsStyleControl: false,
          supportsVoiceCloning: true,
        ),
        voiceCount: 1,
        roleCatalogAvailable: false,
      );
      expect(cloningNoCatalog.supportsVoiceSwitching, isFalse);
      expect(cloningNoCatalog.supportsVoiceCloning, isTrue);
      expect(cloningNoCatalog.supportsStyleControl, isFalse);
      expect(cloningNoCatalog.roleCatalogAvailable, isFalse);
      expect(cloningNoCatalog.canCreateRole, isFalse);
      expect(cloningNoCatalog.hasVoiceListAction, isFalse);

      // Default roleCatalogAvailable tracks supportsStyleControl.
      final cloningDefaultCatalog = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: true,
          modality: 'tts',
          supportsStyleControl: false,
          supportsVoiceCloning: true,
        ),
        voiceCount: 1,
      );
      expect(cloningDefaultCatalog.roleCatalogAvailable, isFalse);
      expect(cloningDefaultCatalog.canCreateRole, isFalse);
      expect(cloningDefaultCatalog.hasVoiceListAction, isFalse);

      final mingSingle = ModelCapabilities.resolve(
        status: const EngineStatus(ready: true, modality: 'tts'),
        voiceCount: 1,
      );
      expect(mingSingle.modality, ModelModality.tts);
      expect(mingSingle.supportsVoiceSwitching, isFalse);
      expect(mingSingle.supportsVoiceCloning, isFalse);
      expect(mingSingle.supportsStyleControl, isFalse);
      expect(mingSingle.roleCatalogAvailable, isFalse);
      expect(mingSingle.canCreateRole, isFalse);
      expect(mingSingle.hasVoiceListAction, isFalse);
      expect(mingSingle.systemTtsEligible, isTrue);
      expect(mingSingle.benchmarkKind, BenchmarkKind.ttsRtf);

      final mingMulti = ModelCapabilities.resolve(
        status: const EngineStatus(ready: true, modality: 'tts'),
        voiceCount: 3,
      );
      expect(mingMulti.modality, ModelModality.tts);
      expect(mingMulti.supportsVoiceSwitching, isTrue);
      expect(mingMulti.canCreateRole, isFalse);
      expect(mingMulti.hasVoiceListAction, isTrue);
      expect(mingMulti.systemTtsEligible, isTrue);
      expect(mingMulti.benchmarkKind, BenchmarkKind.ttsRtf);

      final music = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: true,
          modality: 'music',
          supportsStyleControl: true,
          supportsVoiceCloning: true,
        ),
        voiceCount: 2,
        roleCatalogAvailable: true,
      );
      expect(music.modality, ModelModality.music);
      expect(music.supportsVoiceSwitching, isFalse);
      expect(music.supportsVoiceCloning, isFalse);
      expect(music.supportsStyleControl, isFalse);
      expect(music.roleCatalogAvailable, isFalse);
      expect(music.canCreateRole, isFalse);
      expect(music.hasVoiceListAction, isFalse);
      expect(music.systemTtsEligible, isFalse);
      expect(music.benchmarkKind, BenchmarkKind.musicRtf);

      final unready = ModelCapabilities.resolve(
        status: const EngineStatus(ready: false, modality: 'tts'),
        voiceCount: 0,
      );
      expect(unready.benchmarkKind, BenchmarkKind.none);
      expect(unready.hasVoiceListAction, isFalse);
    });

    test('safeModelDisplayLabel protects user-imported filenames and resolves active catalog', () async {
      addTearDown(ModelCatalog.resetActiveForTest);
      ModelCatalog.resetActiveForTest();
      await ModelCatalog.ensureBundledLoaded();

      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:bellbird-ming-v79:abc123456789',
            modelName: 'ming.qtts',
          ),
          AppStrings.zh,
        ),
        'Ming 3.0 TTS 0.5B',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:bellbird-voxcpm2-v79:abc123456789',
            modelName: 'model.qtts',
          ),
          AppStrings.en,
        ),
        'VoxCPM2 2.0B',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:ming_dense:abc123456789',
            modelName: 'model.qtts',
          ),
          AppStrings.en,
        ),
        'Ming 3.0 TTS 0.5B',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:music_gen:abc123456789',
            modelName: 'ace.qtts',
          ),
          AppStrings.en,
        ),
        'ACE Music V1 Flash',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:music_gen:abc123456789',
            modelName: 'ace.qtts',
          ),
          AppStrings.zh,
        ),
        'ACE Music V1 Flash',
      );
      // Capability-based localization works even with a completely different ID.
      ModelCatalog.updateActive(
        ModelCatalog.tryParseJson('''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-25",
  "models": [
    {
      "id": "custom_music_placeholder",
      "name": "Raw Name",
      "sizeBytes": 0,
      "capabilities": ["music_generation"],
      "status": "coming_soon",
      "targets": {}
    }
  ]
}
''')!,
        isRemote: true,
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:custom_music_placeholder:abc123456789',
            modelName: 'ace.qtts',
          ),
          AppStrings.en,
        ),
        AppStrings.en.modelCapMusicGen,
      );
      ModelCatalog.resetActiveForTest();
      await ModelCatalog.ensureBundledLoaded();
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:custom-safe-pack:abc123456789',
            modelName: 'ming.qtts',
          ),
          AppStrings.zh,
        ),
        'custom-safe-pack',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:../evil:abc123456789',
            modelName: 'ming.qtts',
          ),
          AppStrings.en,
        ),
        'Local model',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:UPPER_CASE:abc123456789',
            modelName: 'ming.qtts',
          ),
          AppStrings.es,
        ),
        'Modelo local',
      );
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'bbpack:only-two-parts',
            modelName: 'ming.qtts',
          ),
          AppStrings.en,
        ),
        'Local model',
      );
      for (final (name, expected) in [
        ('model.qtts', 'model'),
        ('voxcpm2.qtts', 'VoxCPM2 2.0B'),
        ('voxcpm_1.5.qtts', 'voxcpm_1.5'),
      ]) {
        expect(
          safeModelDisplayLabel(
            EngineStatus(
              ready: true,
              modelSourceKey: 'local_apk',
              modelName: name,
            ),
            AppStrings.en,
          ),
          expected,
        );
      }
      expect(
        safeModelDisplayLabel(
          const EngineStatus(
            ready: true,
            modelSourceKey: 'local_apk',
            modelName: 'john_doe_custom.qtts',
          ),
          AppStrings.en,
        ),
        'Local model',
      );
      for (final source in ['private_files', 'external_files', '', 'other']) {
        expect(
          safeModelDisplayLabel(
            EngineStatus(
              ready: true,
              modelSourceKey: source,
              modelName: 'john_doe_private.qtts',
            ),
            AppStrings.zh,
          ),
          '本地模型',
        );
      }
    });
  });

  group('Single-voice navigation, catalog consistency & Model Info Sheet', () {
    testWidgets(
      'Header keeps system_settings_btn; bottom-right shows model_info_btn and safe packId',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
        addTearDown(tester.platformDispatcher.clearLocaleTestValue);

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: false,
          defaultVoiceId: 'lingxiaorou',
          voices: [_mingSingleVoice()],
          engineStatus: const EngineStatus(
            ready: true,
            modelName: '/data/user/0/io.bellbird.tts/files/ming-v79.bbpack',
            modelSourceKey: 'bbpack:bellbird-ming-v79:abc123456789',
            htpActive: true,
            modality: 'tts',
          ),
        );

        await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.byKey(const Key('system_settings_btn')),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byType(PlayerControls),
            matching: find.byKey(const Key('system_settings_btn')),
          ),
          findsNothing,
        );
        expect(find.byKey(const Key('voice_list_btn')), findsNothing);
        expect(find.byKey(const Key('prev_voice_btn')), findsNothing);
        expect(find.byKey(const Key('next_voice_btn')), findsNothing);
        expect(find.byKey(const Key('model_info_btn')), findsOneWidget);
        expect(find.byKey(const Key('open_tts_settings_btn')), findsOneWidget);

        await tester.tap(find.byKey(const Key('model_info_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_info_sheet')), findsOneWidget);
        expect(find.text('音色与模型信息'), findsOneWidget);
        expect(find.text('灵小柔'), findsWidgets);
        // Bundled catalog friendly name is shown; filesystem path is never surfaced.
        expect(
          find.descendant(
            of: find.byKey(const Key('model_info_sheet')),
            matching: find.text('Ming 3.0 TTS 0.5B'),
          ),
          findsOneWidget,
        );
        expect(find.byKey(const Key('model_info_modality_tts')), findsOneWidget);
        expect(find.byKey(const Key('model_info_modality_music')), findsNothing);
        expect(find.textContaining('/data/user'), findsNothing);
        expect(find.text('NPU'), findsWidgets);
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.text('NPU'),
          ),
          findsNothing,
        );
        expect(
          find.textContaining('当前模型内置 1 个音色，不支持音色克隆'),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('model_info_switch_model_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_info_sheet')), findsNothing);
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
        expect(find.byKey(const Key('model_selection_back_btn')), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Single-voice cloning-only without live catalog stays read-only and hides raw local filename',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
        addTearDown(tester.platformDispatcher.clearLocaleTestValue);

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: true,
          defaultVoiceId: 'lingxiaorou',
          voices: [_mingSingleVoice()],
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'john_doe_private.qtts',
            modelSourceKey: 'private_files',
            supportsVoiceCloning: true,
            supportsStyleControl: false,
            htpActive: null,
            modality: 'tts',
          ),
        );

        await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
        expect(find.byKey(const Key('voice_title_picker_trigger')), findsNothing);
        expect(find.byKey(const Key('voice_list_btn')), findsNothing);
        expect(find.byKey(const Key('model_info_btn')), findsOneWidget);
        // Eyebrow also hides user-imported filename and uses Local model fallback.
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.textContaining('john_doe_private'),
          ),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.text(AppStrings.en.modelInfoLocalModelFallback),
          ),
          findsOneWidget,
        );
        expect(find.byKey(const Key('header_backend_badge')), findsNothing);

        await tester.tap(find.byKey(const Key('model_info_btn')));
        await tester.pumpAndSettle();

        final sheet = find.byKey(const Key('model_info_sheet'));
        expect(sheet, findsOneWidget);
        expect(find.textContaining('john_doe_private'), findsNothing);
        expect(
          find.descendant(
            of: sheet,
            matching: find.text(AppStrings.en.modelInfoLocalModelFallback),
          ),
          findsOneWidget,
        );
        expect(find.descendant(of: sheet, matching: find.text('NPU')), findsNothing);
        expect(find.descendant(of: sheet, matching: find.text('CPU')), findsNothing);
        expect(
          find.descendant(of: sheet, matching: find.text('Compute backend')),
          findsNothing,
        );
        expect(
          find.descendant(
            of: sheet,
            matching: find.text(
              AppStrings.en.modelInfoSingleVoiceCloningUnavailableNote,
            ),
          ),
          findsOneWidget,
        );
        expect(find.textContaining('does not support voice cloning'), findsNothing);

        // Settings sheet models row hides private .qtts filename, hides poster
        // import in TTS mode, and updates fallback subtitle live on ZH/ES switch.
        Navigator.of(tester.element(sheet)).pop();
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('system_settings_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('settings_import_poster_row')), findsNothing);
        expect(find.textContaining('john_doe_private'), findsNothing);
        expect(
          find.descendant(
            of: find.byKey(const Key('settings_models_row')),
            matching: find.text(AppStrings.en.modelInfoLocalModelFallback),
          ),
          findsOneWidget,
        );
        final switcher = find.byKey(const Key('language_switcher'));
        for (final (optionKey, expectedStrings) in [
          (const Key('language_option_zh'), AppStrings.zh),
          (const Key('language_option_es'), AppStrings.es),
        ]) {
          await tester.ensureVisible(switcher);
          await tester.pumpAndSettle();
          await tester.tap(switcher);
          await tester.pumpAndSettle();
          final opt = find.byKey(optionKey);
          await tester.ensureVisible(opt);
          await tester.pumpAndSettle();
          await tester.tap(opt);
          await tester.pumpAndSettle();
          expect(find.textContaining('john_doe_private'), findsNothing);
          expect(
            find.descendant(
              of: find.byKey(const Key('settings_models_row')),
              matching: find.text(expectedStrings.modelInfoLocalModelFallback),
            ),
            findsOneWidget,
          );
          expect(
            find.text(expectedStrings.settingsEngineSectionTitle),
            findsOneWidget,
          );
        }
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Single-voice with live role catalog exposes voice_list_btn and create role consistently',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
        addTearDown(tester.platformDispatcher.clearLocaleTestValue);

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: true,
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'voxcpm2.qtts',
            modelSourceKey: 'local_apk',
            supportsVoiceCloning: true,
            supportsStyleControl: true,
            htpActive: true,
            modality: 'tts',
          ),
        );

        await tester.pumpWidget(
          BellbirdApp(bridge: fake, roleApi: _SingleVoiceRoles()),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('prev_voice_btn')), findsNothing);
        expect(find.byKey(const Key('next_voice_btn')), findsNothing);
        expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
        expect(find.byKey(const Key('voice_title_picker_trigger')), findsOneWidget);
        expect(find.byKey(const Key('voice_list_btn')), findsOneWidget);
        expect(find.byKey(const Key('model_info_btn')), findsNothing);
        expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('Music modality capability gating', () {
    testWidgets(
      'Hides all TTS reading controls on Home and TTS-only sections in ReadingSettingsSheet',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
        addTearDown(tester.platformDispatcher.clearLocaleTestValue);

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: false,
          voices: const [],
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'ace-flash-v79.bbpack',
            modelSourceKey: 'bbpack:ace-flash-v79:def456789012',
            htpActive: true,
            modality: 'music',
          ),
        )..musicFavorites = const [
          MusicFavorite(
            id: 'fav_cap_gate',
            title: 'Warm Track',
            presetId: 'rainy_jazz',
            seed: 401,
            bpm: 92,
            caption: 'warm jazz',
            durationMs: 30000,
            sizeBytes: 5760044,
            createdAtMs: 1700000000000,
          ),
        ];

        await tester.pumpWidget(BellbirdApp(bridge: fake));
        await tester.pumpAndSettle();

        // Music slots & global settings are present (5-button Infinity FM deck).
        expect(find.byKey(const Key('music_canvas_slot')), findsOneWidget);
        expect(find.byKey(const Key('music_controls_slot')), findsOneWidget);
        expect(find.byKey(const Key('music_tune_btn')), findsOneWidget);
        expect(find.byKey(const Key('music_skip_btn')), findsOneWidget);
        expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
        expect(find.byKey(const Key('music_favorite_btn')), findsOneWidget);
        expect(find.byKey(const Key('music_library_btn')), findsOneWidget);
        expect(find.byKey(const Key('model_info_btn')), findsNothing);
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.byKey(const Key('system_settings_btn')),
          ),
          findsOneWidget,
        );

        // Zero TTS reading, excerpt, speech play, or onboarding controls.
        expect(find.byType(PlayerControls), findsNothing);
        expect(find.byType(ReadingWindow), findsNothing);
        expect(find.byKey(const Key('excerpt_editor_trigger')), findsNothing);
        expect(find.byKey(const Key('play_pause_btn')), findsNothing);
        expect(find.byKey(const Key('retry_voice_load')), findsNothing);
        expect(find.byKey(const Key('open_tts_settings_btn')), findsNothing);
        expect(find.byKey(const Key('enable_system_tts_bar')), findsNothing);
        expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
        expect(find.byKey(const Key('voice_list_btn')), findsNothing);
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.byKey(const Key('header_modality_icon_music')),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.byKey(const Key('header_modality_icon_tts')),
          ),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.byKey(const Key('header_backend_npu_icon')),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.text('NPU'),
          ),
          findsNothing,
        );

        // Model info sheet explains non-TTS music modality and shows safe packId.
        final homeContext = tester.element(find.byKey(const Key('music_canvas_slot')));
        showModelInfoSheet(
          context: homeContext,
          palette: VoiceItem.placeholder.palette,
          voice: VoiceItem.placeholder,
          engineStatus: fake.engineStatus,
          capabilities: ModelCapabilities.resolve(
            status: fake.engineStatus,
            voiceCount: 0,
          ),
        );
        await tester.pumpAndSettle();
        final musicSheet = find.byKey(const Key('model_info_sheet'));
        expect(
          find.descendant(
            of: musicSheet,
            matching: find.text('ace-flash-v79'),
          ),
          findsOneWidget,
        );
        expect(find.byKey(const Key('model_info_modality_music')), findsOneWidget);
        expect(find.byKey(const Key('model_info_modality_tts')), findsNothing);
        expect(find.text(AppStrings.en.modelInfoMusicNote), findsOneWidget);
        Navigator.of(
          tester.element(find.byKey(const Key('model_info_sheet'))),
        ).pop();
        await tester.pumpAndSettle();

        // ReadingSettingsSheet hides System TTS card, setup steps, battery, and AutoStart.
        await tester.tap(find.byKey(const Key('system_settings_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('language_switcher')), findsOneWidget);
        expect(find.byKey(const Key('settings_models_row')), findsOneWidget);
        expect(find.byKey(const Key('settings_benchmark_row')), findsOneWidget);
        expect(find.text(AppStrings.en.diagnostics), findsOneWidget);
        expect(find.text('bellbird $kBellbirdDisplayVersion'), findsOneWidget);

        expect(find.text(AppStrings.en.systemTtsEngineTitle), findsNothing);
        expect(find.text(AppStrings.en.viewSetupSteps), findsNothing);
        expect(
          find.text(AppStrings.en.settingsSystemReadingSectionTitle),
          findsNothing,
        );
        expect(find.text(AppStrings.en.lockScreenSectionTitle), findsNothing);
        expect(find.text(AppStrings.en.batterySettingsTitle), findsNothing);
        expect(find.text(AppStrings.en.autoStartTitle), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('Narrow 320dp @ 1.35x text scale overflow checks', () {
    for (final (locale, strings) in [
      (const Locale('en', 'US'), AppStrings.en),
      (const Locale('es', 'ES'), AppStrings.es),
      (const Locale('zh', 'CN'), AppStrings.zh),
    ]) {
      testWidgets(
        'Zero overflow for single-voice home & model_info_sheet in ${locale.languageCode}',
        (tester) async {
          tester.platformDispatcher.localesTestValue = [locale];
          tester.platformDispatcher.localeTestValue = locale;
          tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
          tester.view.devicePixelRatio = 2.0;
          addTearDown(() {
            tester.platformDispatcher.clearLocalesTestValue();
            tester.platformDispatcher.clearLocaleTestValue();
            tester.view.reset();
          });

          final fake = FakeVoicePlatformBridge(
            systemDefaultTts: false,
            defaultVoiceId: 'lingxiaorou',
            voices: [_mingSingleVoice()],
            engineStatus: const EngineStatus(
              ready: true,
              modelName: 'bellbird-ming-3.0-tts-v79-official.bbpack',
              modelSourceKey: 'bbpack:bellbird-ming-3-0-tts-v79:abc123456789',
              htpActive: true,
              modality: 'tts',
            ),
          );

          await tester.pumpWidget(
            MediaQuery(
              data: const MediaQueryData(
                size: Size(320, 640),
                padding: EdgeInsets.only(top: 40, bottom: 24),
                textScaler: TextScaler.linear(1.35),
              ),
              child: BellbirdApp(bridge: fake),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);

          await tester.tap(find.byKey(const Key('model_info_btn')));
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('model_info_sheet')), findsOneWidget);
          expect(find.text(strings.modelInfoTitle), findsOneWidget);
          expect(find.text(strings.modelInfoSwitchModelBtn), findsOneWidget);
          expect(tester.takeException(), isNull);
        },
      );

      testWidgets(
        'Zero overflow for music modality home & controls in ${locale.languageCode}',
        (tester) async {
          tester.platformDispatcher.localesTestValue = [locale];
          tester.platformDispatcher.localeTestValue = locale;
          tester.view.physicalSize = const Size(640, 1280);
          tester.view.devicePixelRatio = 2.0;
          addTearDown(() {
            tester.platformDispatcher.clearLocalesTestValue();
            tester.platformDispatcher.clearLocaleTestValue();
            tester.view.reset();
          });

          final fake = FakeVoicePlatformBridge(
            systemDefaultTts: false,
            voices: const [],
            engineStatus: const EngineStatus(
              ready: true,
              modelSourceKey: 'bbpack:ace-flash-v79:abc123456789',
              htpActive: true,
              modality: 'music',
            ),
          )..musicFavorites = const [
            MusicFavorite(
              id: 'fav_cap_overflow',
              title: 'Warm Track',
              presetId: 'rainy_jazz',
              seed: 402,
              bpm: 92,
              caption: 'warm jazz',
              durationMs: 30000,
              sizeBytes: 5760044,
              createdAtMs: 1700000000000,
            ),
          ];

          await tester.pumpWidget(
            MediaQuery(
              data: const MediaQueryData(
                size: Size(320, 640),
                padding: EdgeInsets.only(top: 40, bottom: 24),
                textScaler: TextScaler.linear(1.35),
              ),
              child: BellbirdApp(bridge: fake),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('music_canvas_slot')), findsOneWidget);
          expect(find.byKey(const Key('music_controls_slot')), findsOneWidget);
          expect(tester.takeException(), isNull);
        },
      );
    }
  });

  group('VoiceHeader Refined Plan 1C eyebrow switcher & acceleration icons', () {
    testWidgets(
      'TTS eyebrow switches model directly while title opens voice picker, and shows icon-only NPU/CPU suffix',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
        addTearDown(tester.platformDispatcher.clearLocaleTestValue);

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: true,
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'model.qtts',
            modelSourceKey: 'bbpack:bellbird-voxcpm2-v79:abc123456789',
            htpActive: true,
            supportsStyleControl: true,
            supportsVoiceCloning: true,
            modality: 'tts',
          ),
        );

        await tester.pumpWidget(
          BellbirdApp(bridge: fake, roleApi: FakeRoles()..active = 'natural'),
        );
        await tester.pumpAndSettle();

        final header = find.byType(VoiceHeader);
        expect(
          find.descendant(
            of: header,
            matching: find.byKey(const Key('header_modality_icon_tts')),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: header,
            matching: find.byKey(const Key('header_modality_icon_music')),
          ),
          findsNothing,
        );
        expect(
          find.descendant(
            of: header,
            matching: find.text('VoxCPM2 2.0B'),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: header,
            matching: find.byKey(const Key('header_backend_npu_icon')),
          ),
          findsOneWidget,
        );
        expect(find.descendant(of: header, matching: find.text('NPU')), findsNothing);
        expect(find.descendant(of: header, matching: find.text('CPU')), findsNothing);

        // Tapping ANY part of the eyebrow (modality icon, model name, NPU icon,
        // chevron) opens ModelSelectionPage directly without tooltip interception.
        for (final target in [
          find.byKey(const Key('header_modality_icon_tts')),
          find.byKey(const Key('header_model_label')),
          find.byKey(const Key('header_backend_npu_icon')),
          find.descendant(
            of: find.byKey(const Key('header_model_switcher_btn')),
            matching: find.byIcon(Icons.chevron_right_rounded),
          ),
        ]) {
          await tester.tap(target);
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
          await tester.tap(find.byKey(const Key('model_selection_back_btn')));
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('model_selection_page')), findsNothing);
        }

        // Switch backend to CPU via lifecycle resume -> icon swaps to CPU chip,
        // still zero text, and tapping the CPU chip also opens ModelSelectionPage.
        fake.engineStatus = fake.engineStatus.withAcceleration(false);
        tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
        tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
        await tester.pumpAndSettle();
        expect(
          find.descendant(
            of: header,
            matching: find.byKey(const Key('header_backend_cpu_icon')),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: header,
            matching: find.byKey(const Key('header_backend_npu_icon')),
          ),
          findsNothing,
        );
        expect(find.descendant(of: header, matching: find.text('CPU')), findsNothing);

        await tester.tap(find.byKey(const Key('header_backend_cpu_icon')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
        await tester.tap(find.byKey(const Key('model_selection_back_btn')));
        await tester.pumpAndSettle();

        // Tapping the voice title opens the voice picker sheet.
        await tester.tap(find.byKey(const Key('voice_title_picker_trigger')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsNothing);
        expect(find.byKey(const Key('create_role')), findsOneWidget);
        await tester.tapAt(const Offset(20, 40));
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Remote catalog update resolves new packId in both safeModelDisplayLabel and VoiceHeader',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
        addTearDown(() {
          tester.platformDispatcher.clearLocaleTestValue();
          ModelCatalog.resetActiveForTest();
        });
        ModelCatalog.resetActiveForTest();

        final status = const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ace-step-turbo-v79:def456789012',
          htpActive: true,
          modality: 'music',
        );
        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: false,
          voices: const [],
          engineStatus: status,
        )
          ..musicFavorites = const [
            MusicFavorite(
              id: 'fav_cap_catalog',
              title: 'Warm Track',
              presetId: 'rainy_jazz',
              seed: 403,
              bpm: 92,
              caption: 'warm jazz',
              durationMs: 30000,
              sizeBytes: 5760044,
              createdAtMs: 1700000000000,
            ),
          ]
          ..remoteCatalogJson = '''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-26",
  "models": [
    {
      "id": "ace_step_turbo",
      "name": "ACE-Step Flash Music 2.0B",
      "sizeBytes": 2147483648,
      "capabilities": ["music_generation"],
      "status": "available",
      "targets": {
        "v79": {
          "version": "v1",
          "fileName": "ace-step-turbo-v79.bbpack",
          "sizeBytes": 2147483648,
          "sha256": "",
          "minAppVersionCode": 1,
          "cnPath": "",
          "intlUrl": ""
        }
      }
    }
  ]
}
''';

        await tester.pumpWidget(BellbirdApp(bridge: fake));
        await tester.pumpAndSettle();

        // Silent startup update check fetches the remote catalog and resolves
        // the new packId automatically once the engine is ready.
        expect(
          safeModelDisplayLabel(status, AppStrings.en),
          'ACE-Step Flash Music 2.0B',
        );
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.textContaining('ACE-Step Flash Music 2.0B'),
          ),
          findsOneWidget,
        );
        expect(find.text('ace-step-turbo-v79'), findsNothing);

        // Open ModelSelectionPage and return; catalog resolution persists.
        await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_selection_back_btn')));
        await tester.pumpAndSettle();

        expect(
          safeModelDisplayLabel(status, AppStrings.en),
          'ACE-Step Flash Music 2.0B',
        );
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.textContaining('ACE-Step Flash Music 2.0B'),
          ),
          findsOneWidget,
        );
        expect(find.text('ace-step-turbo-v79'), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );
  });
}
