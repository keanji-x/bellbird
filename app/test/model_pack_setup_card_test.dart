import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/models/model_guide_info.dart';
import 'package:bellbird/models/voice_models.dart';
import 'package:bellbird/screens/braun_voice_home.dart';
import 'package:bellbird/services/tts_platform_channel.dart';

import 'fake_voice_platform_bridge.dart';

const _sd8EliteGuide = DeviceModelGuideInfo(
  socModel: 'SM8750',
  hardware: 'qcom',
  board: 'sun',
  displaySocCode: 'SM8750',
  chipNameZh: '骁龙 8 至尊版',
  chipNameEn: 'Snapdragon 8 Elite',
  targetTag: 'qnn:v79',
  hexagonArch: 'v79',
  supportTier: 'verified',
  recommendedPackFilename: 'bellbird-model-v1-sd8elite-v79.apk',
  downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v79',
);

const _sd8Gen3TabletGuide = DeviceModelGuideInfo(
  socModel: 'SM8650Q',
  hardware: 'qcom',
  board: 'pineapple',
  displaySocCode: 'SM8650Q',
  chipNameZh: '骁龙 8 Gen 3',
  chipNameEn: 'Snapdragon 8 Gen 3',
  targetTag: 'qnn:v75',
  hexagonArch: 'v75',
  supportTier: 'compat',
  recommendedPackFilename: 'bellbird-model-v1-sd8gen3-v75.apk',
  downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v75',
);

const _unknownSocGuide = DeviceModelGuideInfo(
  socModel: 'MT6991',
  hardware: 'mt6991',
  board: 'mt6991',
  displaySocCode: 'MT6991',
  targetTag: 'unknown',
  supportTier: 'unknown',
  recommendedPackFilename: DeviceModelGuideInfo.detectApkFilename,
  downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=other',
);

const _incompatiblePackGuide = DeviceModelGuideInfo(
  socModel: 'SM8650Q',
  hardware: 'qcom',
  board: 'pineapple',
  displaySocCode: 'SM8650Q',
  chipNameZh: '骁龙 8 Gen 3',
  chipNameEn: 'Snapdragon 8 Gen 3',
  targetTag: 'qnn:v75',
  hexagonArch: 'v75',
  supportTier: 'compat',
  recommendedPackFilename: 'bellbird-model-v1-sd8gen3-v75.apk',
  downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v75',
  installedPackCount: 1,
);

void main() {
  testWidgets(
    'Renders Chinese Model Pack Setup Card for SM8750 and handles open, copy, fallback, and recheck',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      String? copiedClipboardText;
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            copiedClipboardText = (call.arguments as Map)['text'] as String?;
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );

      final fake = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        voices: const [],
        engineStatus: const EngineStatus(
          ready: false,
          error: '未找到内置模型文件（.qtts）',
        ),
        deviceModelGuideInfo: _sd8EliteGuide,
      );

      await tester.pumpWidget(BellbirdApp(bridge: fake));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_pack_setup_card')), findsOneWidget);
      expect(find.text('需要安装模型包'), findsOneWidget);
      expect(find.text('骁龙 8 至尊版 (SM8750 · v79)'), findsOneWidget);
      expect(
        find.text('bellbird-model-v1-sd8elite-v79.apk'),
        findsOneWidget,
      );
      expect(find.textContaining('装完无桌面图标'), findsOneWidget);
      expect(find.text('打开下载引导页'), findsOneWidget);
      expect(find.text('复制链接'), findsOneWidget);
      expect(find.text('我已安装，重新检测'), findsOneWidget);

      // 1. Open external download page succeeds with chip-specific deep link.
      await tester.tap(find.byKey(const Key('model_guide_open_url_btn')));
      await tester.pumpAndSettle();
      expect(fake.openedExternalUrls, [
        'https://keanji-x.github.io/bellbird/download.html?chip=v79',
      ]);

      // 2. Open external download page falls back gracefully when no browser is available.
      fake.openExternalUrlResult = false;
      await tester.tap(find.byKey(const Key('model_guide_open_url_btn')));
      await tester.pumpAndSettle();
      expect(
        copiedClipboardText,
        'https://keanji-x.github.io/bellbird/download.html?chip=v79',
      );
      expect(find.text('未能打开系统浏览器，已复制下载链接'), findsOneWidget);

      // 3. Copy link action copies chip-specific download URL and shows feedback.
      copiedClipboardText = null;
      await tester.tap(find.byKey(const Key('model_guide_copy_url_btn')));
      await tester.pumpAndSettle();
      expect(
        copiedClipboardText,
        'https://keanji-x.github.io/bellbird/download.html?chip=v79',
      );
      expect(find.text('已复制下载引导页链接'), findsOneWidget);

      // 4. Recheck while still missing triggers re-init and stays on setup card.
      final callsBeforeRecheck = fake.engineStatusCalls;
      await tester.tap(find.byKey(const Key('model_guide_recheck_btn')));
      await tester.pumpAndSettle();
      expect(fake.engineStatusCalls, greaterThan(callsBeforeRecheck));
      expect(find.byKey(const Key('model_pack_setup_card')), findsOneWidget);
      expect(find.text('仍未检测到可用模型包，请确认已完成安装'), findsOneWidget);

      // 5. After installing Model Pack, Recheck re-initializes and dismisses the card.
      fake.voices = FakeVoicePlatformBridge.sampleSpeakers();
      fake.engineStatus = const EngineStatus(
        ready: true,
        modelName: 'model.qtts',
        htpActive: true,
      );
      await tester.tap(find.byKey(const Key('model_guide_recheck_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_pack_setup_card')), findsNothing);
      expect(find.byKey(const Key('open_tts_settings_btn')), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Renders English Model Pack Setup Card for SM8650Q and updates live on language switch',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2x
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
          ready: false,
          error: '未找到模型文件（.qtts），请安装配套模型包或导入本地模型',
        ),
        deviceModelGuideInfo: _sd8Gen3TabletGuide,
      );

      await tester.pumpWidget(BellbirdApp(bridge: fake));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_pack_setup_card')), findsOneWidget);
      expect(find.text('Model Pack Required'), findsOneWidget);
      expect(find.text('No built-in model (.qtts) found'), findsOneWidget);
      expect(find.text('Snapdragon 8 Gen 3 (SM8650Q · v75)'), findsOneWidget);
      expect(
        find.text('bellbird-model-v1-sd8gen3-v75.apk'),
        findsOneWidget,
      );
      expect(find.text('Open Download Guide'), findsOneWidget);
      expect(find.text('Copy Link'), findsOneWidget);
      expect(find.text('Installed · Recheck'), findsOneWidget);

      // Switch language in Settings while Model Pack Setup Card is visible.
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      final zhOption = find.byKey(const Key('language_option_zh'));
      await tester.ensureVisible(zhOption);
      await tester.tap(zhOption);
      await tester.pumpAndSettle();
      await tester.tapAt(const Offset(10, 20));
      await tester.pumpAndSettle();

      expect(find.text('需要安装模型包'), findsOneWidget);
      expect(find.text('骁龙 8 Gen 3 (SM8650Q · v75)'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Unrecognized SoC guides user to Bellbird-Detect.apk in both ZH and EN',
    (tester) async {
      tester.view.physicalSize = const Size(784, 1744);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(tester.view.reset);

      for (final locale in const [Locale('zh', 'CN'), Locale('en', 'US')]) {
        tester.platformDispatcher.localesTestValue = [locale];
        tester.platformDispatcher.localeTestValue = locale;

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: false,
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: _unknownSocGuide,
        );
        await tester.pumpWidget(
          BellbirdApp(key: ValueKey('unknown_${locale.languageCode}'), bridge: fake),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_pack_setup_card')), findsOneWidget);
        expect(find.text('Bellbird-Detect.apk'), findsOneWidget);
        if (locale.languageCode == 'zh') {
          expect(find.text('未识别芯片 (MT6991)'), findsOneWidget);
          expect(find.text('建议先检测'), findsOneWidget);
        } else {
          expect(find.text('Unrecognized SoC (MT6991)'), findsOneWidget);
          expect(find.text('Recommended Tool'), findsOneWidget);
        }
        expect(tester.takeException(), isNull);
      }

      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    },
  );

  testWidgets(
    'Zero layout overflow on 392x872 and 320dp @ 1.35x text scale in both ZH and EN',
    (tester) async {
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final scenarios = [
        (
          name: '392x872_zh_v79',
          size: const Size(392, 872),
          scale: 1.0,
          locale: const Locale('zh', 'CN'),
          guide: _sd8EliteGuide,
        ),
        (
          name: '392x872_en_v75',
          size: const Size(392, 872),
          scale: 1.0,
          locale: const Locale('en', 'US'),
          guide: _sd8Gen3TabletGuide,
        ),
        (
          name: '320dp_135x_zh_incompatible',
          size: const Size(320, 640),
          scale: 1.35,
          locale: const Locale('zh', 'CN'),
          guide: _incompatiblePackGuide,
        ),
        (
          name: '320dp_135x_en_incompatible',
          size: const Size(320, 640),
          scale: 1.35,
          locale: const Locale('en', 'US'),
          guide: _incompatiblePackGuide,
        ),
        (
          name: '320dp_135x_zh_unknown',
          size: const Size(320, 640),
          scale: 1.35,
          locale: const Locale('zh', 'CN'),
          guide: _unknownSocGuide,
        ),
        (
          name: '320dp_135x_en_unknown',
          size: const Size(320, 640),
          scale: 1.35,
          locale: const Locale('en', 'US'),
          guide: _unknownSocGuide,
        ),
        (
          name: '392x872_es_v75',
          size: const Size(392, 872),
          scale: 1.0,
          locale: const Locale('es', 'ES'),
          guide: _sd8Gen3TabletGuide,
        ),
        (
          name: '320dp_135x_es_incompatible',
          size: const Size(320, 640),
          scale: 1.35,
          locale: const Locale('es', 'MX'),
          guide: _incompatiblePackGuide,
        ),
        (
          name: '320dp_135x_es_unknown',
          size: const Size(320, 640),
          scale: 1.35,
          locale: const Locale('es', '419'),
          guide: _unknownSocGuide,
        ),
      ];

      for (final sc in scenarios) {
        tester.platformDispatcher.localesTestValue = [sc.locale];
        tester.platformDispatcher.localeTestValue = sc.locale;
        tester.view.physicalSize = sc.size * 2.0;
        tester.view.devicePixelRatio = 2.0;

        final fake = FakeVoicePlatformBridge(
          systemDefaultTts: false,
          voices: const [],
          engineStatus: const EngineStatus(
            ready: false,
            error: '未找到内置模型文件（.qtts）',
          ),
          deviceModelGuideInfo: sc.guide,
        );

        await tester.pumpWidget(
          MediaQuery(
            data: MediaQueryData(
              size: sc.size,
              padding: const EdgeInsets.only(top: 40, bottom: 24),
              textScaler: TextScaler.linear(sc.scale),
            ),
            child: MaterialApp(
              key: ValueKey(sc.name),
              home: BraunVoiceHome(bridge: fake),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_pack_setup_card')), findsOneWidget);
        if (sc.guide.installedPackCount > 0) {
          expect(
            find.byKey(const Key('model_guide_incompatible_hint')),
            findsOneWidget,
          );
        }
        // Verify all three interactive buttons are reachable even on 320dp @ 1.35x.
        for (final btnKey in const [
          Key('model_guide_open_url_btn'),
          Key('model_guide_recheck_btn'),
          Key('model_guide_copy_url_btn'),
        ]) {
          final finder = find.byKey(btnKey);
          await tester.ensureVisible(finder);
          await tester.pumpAndSettle();
          expect(finder, findsOneWidget);
        }
        expect(tester.takeException(), isNull, reason: 'Overflow in ${sc.name}');
      }
    },
  );

  testWidgets(
    'AndroidVoicePlatformBridge invokes getDeviceModelGuideInfo and openExternalUrl over MethodChannel',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      final messenger = tester.binding.defaultBinaryMessenger;
      String? lastOpenedUrl;
      messenger.setMockMethodCallHandler(channel, (call) async {
        if (call.method == 'getDeviceModelGuideInfo') {
          return <String, Object>{
            'socModel': 'SM8650Q',
            'hardware': 'qcom',
            'board': 'pineapple',
            'displaySocCode': 'SM8650Q',
            'chipNameZh': '骁龙 8 Gen 3',
            'chipNameEn': 'Snapdragon 8 Gen 3',
            'targetTag': 'qnn:v75',
            'hexagonArch': 'v75',
            'supportTier': 'compat',
            'recommendedPackFilename':
                'bellbird-model-v1-sd8gen3-v75.apk',
            'downloadUrl':
                'https://keanji-x.github.io/bellbird/download.html?chip=v75',
            'installedPackCount': 0,
            'engineReady': false,
          };
        }
        if (call.method == 'openExternalUrl') {
          lastOpenedUrl = (call.arguments as Map)['url'] as String?;
          return lastOpenedUrl?.startsWith('https://') == true;
        }
        return null;
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      final bridge = AndroidVoicePlatformBridge();
      final info = await bridge.getDeviceModelGuideInfo();
      expect(info.targetTag, 'qnn:v75');
      expect(info.displaySocCode, 'SM8650Q');
      expect(info.chipNameZh, '骁龙 8 Gen 3');
      expect(info.chipNameEn, 'Snapdragon 8 Gen 3');
      expect(
        info.recommendedPackFilename,
        'bellbird-model-v1-sd8gen3-v75.apk',
      );
      expect(
        info.downloadUrl,
        'https://keanji-x.github.io/bellbird/download.html?chip=v75',
      );

      expect(
        await bridge.openExternalUrl(info.downloadUrl),
        isTrue,
      );
      expect(lastOpenedUrl, info.downloadUrl);
      expect(await bridge.openExternalUrl('http://example.com'), isFalse);
    },
  );
}
