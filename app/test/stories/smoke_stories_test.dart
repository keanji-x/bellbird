import 'dart:io';

import 'package:bellbird/core/platform/model_store_bridge_api.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import '../fake_voice_platform_bridge.dart';
import 'story_runner.dart';

const _guide = DeviceModelGuideInfo(
  socModel: 'SM8750',
  hardware: 'qcom',
  board: 'sun',
  displaySocCode: 'SM8750',
  chipNameZh: '骁龙 8 至尊版',
  chipNameEn: 'Snapdragon 8 Elite',
  targetTag: 'qnn:v79',
  hexagonArch: 'v79',
  supportTier: 'verified',
  appVersionCode: 400,
);
const _mingKey = 'bbpack:bellbird-ming-v79:sig_ming';
const _mingInstalled = InstalledLocalModel(
  fileName: 'bellbird-ming-v79',
  sizeBytes: 1844597714,
  sourceKey: _mingKey,
  packId: 'bellbird-ming-v79',
  modelId: 'ming_dense',
  modelFile: 'model.qtts',
  version: 'v1.0.0-beta.7',
  targetArch: 'v79',
  hasAccel: true,
  minAppVersionCode: 7,
  compatible: true,
  format: 'bbpack',
);
const _musicStatus = EngineStatus(
  ready: true,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-npu-v79:0123456789ab',
  htpActive: true,
  modality: 'music',
);

void main() {
  setUpAll(() async {
    TestWidgetsFlutterBinding.ensureInitialized();
    await StoryRunner.ensureFonts();
  });
  tearDownAll(StoryRunner.flushManifest);

  testWidgets('Story 1: onboarding model guide and ready-to-manage switch', (
    tester,
  ) async {
    final catalogJson = File('assets/models.json').readAsStringSync();
    final runner = StoryRunner(tester: tester, storyId: 's1_onboarding_models');
    final missing = FakeVoicePlatformBridge(
      voices: const [],
      engineStatus: const EngineStatus(
        ready: false,
        error: '未找到内置模型文件（.qtts）',
      ),
      deviceModelGuideInfo: _guide,
    )..remoteCatalogJson = catalogJson;

    await runner.mount(bridge: missing, appKey: const ValueKey('s1_std'));
    await runner.step('onboarding_standard', () async {
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
      expect(find.byKey(const Key('model_row_music_gen')), findsOneWidget);
    });

    await runner.mount(
      bridge: missing,
      viewport: StoryViewport.narrow,
      appKey: const ValueKey('s1_narrow'),
    );
    await runner.step('onboarding_narrow_320dp', () async {
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    });

    final ready = FakeVoicePlatformBridge(
      systemDefaultTts: true,
      engineStatus: const EngineStatus(
        ready: true,
        modelName: 'model.qtts',
        modelSourceKey: _mingKey,
        htpActive: true,
        modality: 'tts',
      ),
      deviceModelGuideInfo: _guide,
    )
      ..remoteCatalogJson = catalogJson
      ..installedLocalModels = const [_mingInstalled];

    await runner.mount(bridge: ready, appKey: const ValueKey('s1_ready'));
    await runner.step('open_model_manage', () async {
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
    });
    await runner.step('verify_dedup_and_return', () async {
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('model_row_ming_dense')), findsNothing);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
      await tester.tap(find.byKey(const Key('model_selection_back_btn')));
    });
    expect(find.byKey(const Key('model_selection_page')), findsNothing);
    expect(find.byKey(const Key('header_model_switcher_btn')), findsOneWidget);
  });

  testWidgets('Story 2: TTS reading smoke journey', (tester) async {
    final runner = StoryRunner(tester: tester, storyId: 's2_tts_reading');
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);

    await runner.mount(bridge: bridge, appKey: const ValueKey('s2_std'));
    await runner.step('tts_ready', () async {
      expect(find.byKey(const Key('play_pause_btn')), findsOneWidget);
      expect(find.byKey(const Key('next_voice_btn')), findsOneWidget);
      expect(find.byKey(const Key('voice_list_btn')), findsOneWidget);
      expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);
    });
    await runner.step(
      'tts_play',
      () async {
        await tester.tap(find.byKey(const Key('play_pause_btn')));
        bridge.emit();
      },
      settle: false,
      pumpDuration: const Duration(milliseconds: 350),
    );
    final initialVoice = bridge.defaultVoiceId;
    await runner.step('tts_next_voice', () async {
      await tester.tap(find.byKey(const Key('next_voice_btn')));
      expect(bridge.defaultVoiceId, isNot(initialVoice));
    });
    await runner.step('tts_stop', () async {
      await tester.tap(find.byKey(const Key('play_pause_btn')));
      expect(bridge.stopCount, greaterThan(0));
    });
    await runner.step('tts_voice_list', () async {
      await tester.tap(find.byKey(const Key('voice_list_btn')));
    });
    expect(find.byKey(const ValueKey('voice_row_speaker_warm')), findsOneWidget);
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();

    await runner.mount(
      bridge: bridge,
      viewport: StoryViewport.narrow,
      appKey: const ValueKey('s2_narrow'),
    );
    await runner.step('tts_settings_narrow_320dp', () async {
      await tester.tap(find.byKey(const Key('system_settings_btn')));
    });
    expect(find.byKey(const Key('language_switcher')), findsOneWidget);
  });

  testWidgets('Story 3: Infinity FM coarse smoke journey', (tester) async {
    final runner = StoryRunner(tester: tester, storyId: 's3_infinity_fm');
    final bridge = FakeVoicePlatformBridge(
      voices: const [],
      engineStatus: _musicStatus,
    )..musicFavorites = const [
        MusicFavorite(
          id: 'fav_seed', title: 'Lo-Fi Piano', presetId: 'lofi_piano',
          seed: 1001, bpm: 84, caption: 'warm lofi piano',
          durationMs: 30000, sizeBytes: 5760044, createdAtMs: 1700000000000,
        ),
      ];

    await runner.mount(bridge: bridge, appKey: const ValueKey('s3_music'));
    await runner.step('fm_ready', () async {
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.byKey(const Key('music_skip_btn')), findsOneWidget);
      expect(find.byKey(const Key('header_model_switcher_btn')), findsOneWidget);
    });
    await runner.step(
      'fm_playing',
      () async {
        await tester.tap(find.byKey(const Key('music_play_btn')));
        await tester.pump();
        expect(
          bridge.musicStartCalls.isNotEmpty ||
              bridge.musicPlayedFavoriteIds.isNotEmpty,
          isTrue,
        );
        final segId = bridge.musicStartCalls.isNotEmpty
            ? bridge.musicStartCalls.first.segmentId
            : bridge.musicPlayedFavoriteIds.first;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 12000,
            durationMs: 30000,
            bufferedNext: true,
            bufferedMs: 30000,
            amplitude: 0.62,
            segmentId: segId,
            seed: 1001,
            presetId: 'lofi_piano',
          ),
        );
      },
      settle: false,
      pumpDuration: const Duration(milliseconds: 300),
    );
    await runner.step(
      'fm_skip_and_pause',
      () async {
        await tester.tap(find.byKey(const Key('music_skip_btn')));
        await tester.pump(const Duration(milliseconds: 200));
        await tester.tap(find.byKey(const Key('music_play_btn')));
      },
      settle: false,
      pumpDuration: const Duration(milliseconds: 250),
    );
    await runner.step('fm_model_switcher', () async {
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
    });
    expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    await tester.tap(find.byKey(const Key('model_selection_back_btn')));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
  });
}
