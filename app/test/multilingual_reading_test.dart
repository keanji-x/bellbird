import 'dart:async';

import 'package:bellbird/core/capabilities/model_capabilities.dart';
import 'package:bellbird/core/design/braun_script_stage.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/language_registry_gen.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/features/models/model_info_sheet.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/features/tts_reading/excerpt_editor_sheet.dart';
import 'package:bellbird/features/tts_reading/home_playback_controller.dart';
import 'package:bellbird/features/tts_reading/reading_language_picker_sheet.dart';
import 'package:bellbird/features/tts_reading/reading_language_policy.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/main.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

const List<String> _voxcpm30 = [
  'zh', 'en', 'th', 'es', 'ja', 'ko', 'de', 'fr', 'vi', 'id',
  'ar', 'ru', 'pt', 'it', 'tr', 'pl', 'nl', 'hi', 'ms', 'tl',
  'sv', 'da', 'fi', 'no', 'el', 'he', 'sw', 'my', 'km', 'lo',
];

const List<String> _ming7 = ['zh', 'en', 'de', 'es', 'fr', 'ko', 'ja'];

void main() {
  setUp(ModelCatalog.resetActiveForTest);

  group('LanguageRegistryGen', () {
    test('contains all 30 languages with accurate script classifications and aliases', () {
      expect(LanguageRegistryGen.all, hasLength(30));
      expect(LanguageRegistryGen.byCode.keys, containsAll(_voxcpm30));
      expect(LanguageRegistryGen.defaultSupportedLanguages, ['zh', 'en']);

      // Alias normalization.
      expect(LanguageRegistryGen.canonicalCode('cmn-Hans'), 'zh');
      expect(LanguageRegistryGen.canonicalCode('fil-PH'), 'tl');
      expect(LanguageRegistryGen.canonicalCode('nb_NO'), 'no');
      expect(LanguageRegistryGen.canonicalCode('iw'), 'he');
      expect(LanguageRegistryGen.canonicalCode('in-ID'), 'id');
      expect(LanguageRegistryGen.canonicalCode('bur'), 'my');
      expect(LanguageRegistryGen.canonicalCode('zho-CHN'), 'zh');
      expect(LanguageRegistryGen.primarySubtag('  JA_jp  '), 'ja');
      expect(LanguageRegistryGen.primarySubtag(''), isNull);
      expect(LanguageRegistryGen.primarySubtag(null), isNull);

      // Script classifications.
      expect(LanguageRegistryGen.lookup('ar')!.isRtl, isTrue);
      expect(LanguageRegistryGen.lookup('he')!.isRtl, isTrue);
      expect(LanguageRegistryGen.lookup('en')!.isRtl, isFalse);

      for (final tall in ['th', 'my', 'km', 'lo']) {
        expect(
          LanguageRegistryGen.lookup(tall)!.isTallScript,
          isTrue,
          reason: '$tall must be marked tall script',
        );
      }
      expect(LanguageRegistryGen.lookup('zh')!.isTallScript, isFalse);

      // normalizeSupportedLanguages deduplicates, preserves order, keeps future codes.
      expect(
        LanguageRegistryGen.normalizeSupportedLanguages([
          'cmn-CN',
          'zh',
          'fil-PH',
          'tl',
          'zzz', // future 3-letter code
          'xx', // future 2-letter code
          'invalid-12345',
          123,
          null,
          '',
        ]),
        ['zh', 'tl', 'zzz', 'xx'],
      );
      expect(LanguageRegistryGen.normalizeSupportedLanguages(const []), isEmpty);
    });

    test('SamplePassage.forReadingLanguage covers all 30 languages and unknown future codes', () {
      expect(SamplePassage.forReadingLanguage('zh').id, 'autumn_letter');
      expect(SamplePassage.forReadingLanguage('en').id, 'harbor_dawn');
      expect(SamplePassage.forReadingLanguage('es').id, 'harbor_dawn_es');
      expect(SamplePassage.forReadingLanguage('th').id, 'harbor_dawn_th');

      for (final code in _voxcpm30) {
        final p = SamplePassage.forReadingLanguage(code);
        expect(p.lines, isNotEmpty, reason: 'empty lines for $code');
        expect(p.fullText.trim(), isNotEmpty, reason: 'empty fullText for $code');
        expect(p.languageCode, code);
        expect(p.isCustom, isFalse);
      }

      // Unknown future code returns an empty placeholder without faking English text.
      final future = SamplePassage.forReadingLanguage('quz');
      expect(future.id, 'unlisted_quz');
      expect(future.languageCode, 'quz');
      expect(future.title, 'QUZ');
      expect(future.hasContent, isFalse);
      expect(future.lines, isEmpty);
    });
  });

  group('EngineStatus & ModelCapabilities supportedLanguages', () {
    test('parses supportedLanguages, clears on music/unready, preserves in withAcceleration, and compares values', () {
      final tts = EngineStatus.fromMap(const {
        'ready': true,
        'modality': 'tts',
        'supportedLanguages': ['cmn', 'en-US', 'ja', 'en', 'xyz'],
      });
      expect(tts.supportedLanguages, ['zh', 'en', 'ja', 'xyz']);
      expect(tts.withAcceleration(true).supportedLanguages, ['zh', 'en', 'ja', 'xyz']);
      expect(EngineStatus.fromMap({'ready': true}).supportedLanguages, isEmpty);
      expect(EngineStatus.fromMap({'ready': true, 'supportedLanguages': 'zh'}).supportedLanguages, isEmpty);
      expect(EngineStatus.fromMap({'ready': true, 'supportedLanguages': []}).supportedLanguages, isEmpty);

      final capA = ModelCapabilities.resolve(status: tts, voiceCount: 2);
      final capB = ModelCapabilities.resolve(
        status: EngineStatus.fromMap(const {
          'ready': true,
          'modality': 'tts',
          'supportedLanguages': ['zh', 'en', 'ja', 'xyz'],
        }),
        voiceCount: 2,
      );
      final capDiff = ModelCapabilities.resolve(
        status: EngineStatus.fromMap(const {
          'ready': true,
          'modality': 'tts',
          'supportedLanguages': ['zh', 'en'],
        }),
        voiceCount: 2,
      );
      expect(capA, equals(capB));
      expect(capA.hashCode, equals(capB.hashCode));
      expect(capA, isNot(equals(capDiff)));
      expect(capA.hasSupportedLanguages, isTrue);
      expect(capA.hasMultipleLanguages, isTrue);
      expect(capA.supportsLanguage('cmn-Hans'), isTrue);
      expect(capA.supportsLanguage('th'), isFalse);

      final musicCap = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: true,
          modality: 'music',
          supportedLanguages: _voxcpm30,
        ),
        voiceCount: 0,
      );
      expect(musicCap.supportedLanguages, isEmpty);
      expect(musicCap.hasSupportedLanguages, isFalse);

      final unreadyCap = ModelCapabilities.resolve(
        status: const EngineStatus(
          ready: false,
          modality: 'tts',
          supportedLanguages: _voxcpm30,
        ),
        voiceCount: 0,
      );
      expect(unreadyCap.supportedLanguages, isEmpty);

      // EngineStatus value equality (including supportedLanguages list contents).
      final stA = EngineStatus.fromMap(const {
        'ready': true,
        'engineGeneration': 2,
        'modelName': 'voxcpm2.qtts',
        'supportedLanguages': ['zh', 'en', 'uk'],
      });
      final stB = EngineStatus.fromMap(const {
        'ready': true,
        'engineGeneration': 2,
        'modelName': 'voxcpm2.qtts',
        'supportedLanguages': ['zh', 'en', 'uk'],
      });
      final stDiff = EngineStatus.fromMap(const {
        'ready': true,
        'engineGeneration': 2,
        'modelName': 'voxcpm2.qtts',
        'supportedLanguages': ['zh', 'en'],
      });
      expect(stA, equals(stB));
      expect(stA.hashCode, equals(stB.hashCode));
      expect(stA, isNot(equals(stDiff)));
    });
  });

  group('resolveReadingLanguage & HomePlaybackController', () {
    test('resolves preferred, ui locale, fallback order, and legacy empty list', () {
      // Legacy empty list.
      expect(
        resolveReadingLanguage(supportedLanguages: const [], uiLanguageCode: 'th'),
        const ReadingLanguageResolution(activeCode: 'th', didFallback: false),
      );
      // Preferred wins when supported.
      expect(
        resolveReadingLanguage(
          supportedLanguages: _voxcpm30,
          uiLanguageCode: 'zh',
          preferredLanguageCode: 'ar',
        ),
        const ReadingLanguageResolution(activeCode: 'ar', didFallback: false),
      );
      // UI language wins when supported and preferred absent/unsupported.
      expect(
        resolveReadingLanguage(
          supportedLanguages: _ming7,
          uiLanguageCode: 'es',
          preferredLanguageCode: 'th',
        ),
        const ReadingLanguageResolution(activeCode: 'es', didFallback: false),
      );
      // Thai UI on Ming 3.0 falls back to en with didFallback=true.
      expect(
        resolveReadingLanguage(
          supportedLanguages: _ming7,
          uiLanguageCode: 'th',
        ),
        const ReadingLanguageResolution(
          activeCode: 'en',
          didFallback: true,
          unsupportedLanguageCode: 'th',
        ),
      );
      // Fallback prefers zh if en missing.
      expect(
        resolveReadingLanguage(
          supportedLanguages: const ['zh', 'ja'],
          uiLanguageCode: 'th',
        ),
        const ReadingLanguageResolution(
          activeCode: 'zh',
          didFallback: true,
          unsupportedLanguageCode: 'th',
        ),
      );
      // Fallback uses first element if neither en nor zh present.
      expect(
        resolveReadingLanguage(
          supportedLanguages: const ['ar', 'he'],
          uiLanguageCode: 'th',
        ),
        const ReadingLanguageResolution(
          activeCode: 'ar',
          didFallback: true,
          unsupportedLanguageCode: 'th',
        ),
      );
    });

    test('isRtlLanguageOrText checks both registry code and custom RTL text', () {
      expect(isRtlLanguageOrText('ar', const ['hello']), isTrue);
      expect(isRtlLanguageOrText('he', const ['hello']), isTrue);
      expect(isRtlLanguageOrText('en', const ['hello']), isFalse);
      expect(isRtlLanguageOrText('en', const ['مرحبا بالعالم']), isTrue);
      expect(isRtlLanguageOrText(null, const ['שלום עולם']), isTrue);
    });

    test('VoxCPM2 30-language switching passes ja/ar/he scripts to startPreview', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportsStyleControl: true,
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: FakeRoles(),
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      for (final code in ['ja', 'ar', 'he']) {
        await ctrl.selectReadingLanguage(code);
        expect(ctrl.readingLanguage.activeCode, code);
        expect(ctrl.passage.languageCode, code);
        await ctrl.startPreview(startProgress: 0.0);
        expect(fake.lastPreviewText, LanguageRegistryGen.lookup(code)!.sampleText);
      }
    });

    test('Thai UI on Ming 3.0 safely falls back to English and never feeds Thai text', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        defaultVoiceId: 'lingxiaorou',
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'lingxiaorou',
            'display_name': '灵小柔',
            'language_tag': 'zh-CN',
          }),
        ],
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'ming.qtts',
          supportedLanguages: _ming7,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'th',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      expect(ctrl.readingLanguage.activeCode, 'en');
      expect(ctrl.readingLanguage.didFallback, isTrue);
      expect(ctrl.readingLanguage.unsupportedLanguageCode, 'th');
      expect(ctrl.passage.languageCode, 'en');

      await ctrl.startPreview(startProgress: 0.0);
      expect(fake.lastPreviewText, isNotNull);
      expect(
        RegExp(r'[\u0E00-\u0E7F]').hasMatch(fake.lastPreviewText!),
        isFalse,
      );
    });

    test('hot reload from VoxCPM2 (ar) to Ming 3.0 falls back cleanly', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      await ctrl.selectReadingLanguage('ar');
      expect(ctrl.readingLanguage.activeCode, 'ar');

      // Hot-switch to Ming 3.0 (no Arabic support; zh is supported).
      fake.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        supportedLanguages: _ming7,
      );
      await ctrl.reloadVoices();

      expect(ctrl.readingLanguage.activeCode, 'zh');
      expect(ctrl.readingLanguage.didFallback, isFalse);
      expect(ctrl.passage.languageCode, 'zh');
    });

    test('P1-1: selectPassage rejects stale unsupported passage after hot switch', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 2,
          modelName: 'ming.qtts',
          supportedLanguages: _ming7,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'th',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      ctrl.selectPassage(SamplePassage.thaiDefault);
      await Future<void>.delayed(Duration.zero);

      expect(ctrl.passage.languageCode, 'en');
      expect(fake.starts, 0);
      expect(fake.lastPreviewText, isNull);
    });

    test('P1-1: startPreview skips native call for unlisted future language with empty sample', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'future.qtts',
          supportedLanguages: ['uk'],
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'en',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      expect(ctrl.passage.id, 'unlisted_uk');
      expect(ctrl.passage.hasContent, isFalse);
      await ctrl.startPreview(startProgress: 0.0);
      expect(fake.starts, 0);
      expect(ctrl.phase, PreviewPhase.ready);
    });

    test('P1-2: delayed selectVoice callback never starts playback after selectReadingLanguage', () async {
      final gate = Completer<void>();
      final fake = _GatedVoiceBridge(
        gate: gate,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      final targetVoice = fake.voices!.last;
      final selectFuture = ctrl.selectVoice(targetVoice, fromSheet: true);
      await ctrl.selectReadingLanguage('ja');
      gate.complete();
      await selectFuture;
      await Future<void>.delayed(Duration.zero);

      expect(ctrl.readingLanguage.activeCode, 'ja');
      expect(ctrl.passage.languageCode, 'ja');
      expect(fake.starts, 0);
      expect(fake.lastPreviewText, isNull);
    });
  });

  group('Multilingual UI widgets', () {
    testWidgets('ReadingLanguagePickerSheet scrolls all 30 languages and selects accurately', (
      tester,
    ) async {
      String? picked;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => ElevatedButton(
                onPressed: () => showReadingLanguagePickerSheet(
                  context: context,
                  palette: MorandiPalette.slateMist,
                  supportedLanguages: _voxcpm30,
                  activeLanguageCode: 'zh',
                  onSelectLanguage: (code) => picked = code,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.text('open'));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('reading_language_picker_sheet')), findsOneWidget);
      final listFinder = find.byKey(const Key('reading_language_list'));
      final loFinder = find.byKey(const ValueKey('reading_language_option_lo'));
      await tester.scrollUntilVisible(
        loFinder,
        240,
        scrollable: find.descendant(
          of: listFinder,
          matching: find.byType(Scrollable),
        ),
      );
      await tester.tap(loFinder);
      await tester.pumpAndSettle();
      expect(picked, 'lo');
      expect(tester.takeException(), isNull);
    });

    testWidgets('RTL Directionality applies in ReadingWindow and ExcerptEditorSheet', (
      tester,
    ) async {
      final arPassage = SamplePassage.forReadingLanguage('ar');
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 320,
              height: 480,
              child: ReadingWindow(
                lines: arPassage.lines,
                activeLine: 0,
                ink: MorandiPalette.slateMist.ink,
                palette: MorandiPalette.slateMist,
                readingLanguageCode: 'ar',
                metaTitle: arPassage.title,
                onSelect: (_) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final stageFinder = find.byType(BraunScriptStage);
      final stage = tester.widget<BraunScriptStage>(stageFinder);
      expect(stage.textDirection, TextDirection.rtl);
      expect((stage.padding as EdgeInsets).right, greaterThanOrEqualTo(54));

      // ExcerptEditorSheet applies RTL to input field and Arabic sample row.
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => ElevatedButton(
                onPressed: () => showExcerptEditorSheet(
                  context: context,
                  palette: MorandiPalette.slateMist,
                  currentPassage: arPassage,
                  supportedLanguages: _voxcpm30,
                  activeReadingLanguageCode: 'ar',
                  onSelectPassage: (_) {},
                ),
                child: const Text('open_excerpt'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_excerpt'));
      await tester.pumpAndSettle();

      final fieldDir = find.ancestor(
        of: find.byKey(const Key('custom_audition_text_field')),
        matching: find.byType(Directionality),
      );
      expect(
        tester.widget<Directionality>(fieldDir.first).textDirection,
        TextDirection.rtl,
      );
      expect(tester.takeException(), isNull);
    });

    testWidgets('ModelInfoSheet and ModelSelectionPage display 30 vs 7 languages accurately', (
      tester,
    ) async {
      await ModelCatalog.ensureBundledLoaded();
      final fake = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'bbpack:voxcpm2-v79:abc123456789',
          supportsStyleControl: true,
          supportsVoiceCloning: true,
          supportedLanguages: _voxcpm30,
          htpActive: true,
        ),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ModelSelectionPage(
              bridge: fake,
              palette: MorandiPalette.slateMist,
              guide: fake.deviceModelGuideInfo,
              engineStatus: fake.engineStatus,
              onboarding: true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('30'), findsWidgets);
      expect(find.textContaining('7'), findsWidgets);
      expect(tester.takeException(), isNull);

      // ModelInfoSheet for 30-language VoxCPM2.
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => ElevatedButton(
                onPressed: () => showModelInfoSheet(
                  context: context,
                  palette: MorandiPalette.slateMist,
                  voice: FakeVoicePlatformBridge.sampleSpeakers().first,
                  engineStatus: fake.engineStatus,
                  capabilities: ModelCapabilities.resolve(
                    status: fake.engineStatus,
                    voiceCount: 4,
                  ),
                ),
                child: const Text('open_info'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_info'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_info_languages_row')), findsOneWidget);
      expect(find.text(AppStrings.en.modelLanguageCount(30)), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    testWidgets('Home reading language trigger and Ming fallback notice fit 320dp @ 1.35x without overflow', (
      tester,
    ) async {
      tester.platformDispatcher.localesTestValue = const [Locale('th', 'TH')];
      tester.platformDispatcher.localeTestValue = const Locale('th', 'TH');
      tester.view.physicalSize = const Size(640, 1280);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final fake = FakeVoicePlatformBridge(
        appLanguage: 'th',
        defaultVoiceId: 'lingxiaorou',
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'lingxiaorou',
            'display_name': '灵小柔',
            'language_tag': 'zh-CN',
          }),
        ],
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'ming.qtts',
          supportedLanguages: _ming7,
          htpActive: true,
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

      expect(find.byKey(const Key('reading_language_trigger')), findsOneWidget);
      expect(find.byKey(const Key('reading_language_fallback_notice')), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Open picker from home trigger and pick Japanese.
      await tester.ensureVisible(find.byKey(const Key('reading_language_trigger')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('reading_language_trigger')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('reading_language_picker_sheet')), findsOneWidget);
      expect(find.byKey(const ValueKey('reading_language_option_th')), findsNothing);
      await tester.tap(find.byKey(const ValueKey('reading_language_option_ja')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('reading_language_fallback_notice')), findsNothing);
      expect(find.text('日本語'), findsWidgets);
      final jaTriggerBox = tester.getRect(
        find.byKey(const Key('reading_language_trigger')),
      );
      expect(jaTriggerBox.width, greaterThanOrEqualTo(44.0));
      expect(jaTriggerBox.height, greaterThanOrEqualTo(44.0));
      expect(tester.takeException(), isNull);
    });

    testWidgets('P2-3: narrow 320dp @ 1.35x has zero trigger/content overlap and zero overflow across sheets', (
      tester,
    ) async {
      tester.platformDispatcher.localesTestValue = const [Locale('th', 'TH')];
      tester.platformDispatcher.localeTestValue = const Locale('th', 'TH');
      tester.view.physicalSize = const Size(640, 1280);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final fake = FakeVoicePlatformBridge(
        appLanguage: 'th',
        defaultVoiceId: 'lingxiaorou',
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'lingxiaorou',
            'display_name': '灵小柔',
            'language_tag': 'zh-CN',
          }),
        ],
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'ming.qtts',
          supportedLanguages: _ming7,
          htpActive: true,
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

      expect(find.byKey(const Key('reading_language_bar')), findsNothing);
      final triggerFinder = find.byKey(const Key('reading_language_trigger'));
      expect(triggerFinder, findsOneWidget);
      // No solid triangle anywhere inside the footer language trigger.
      expect(
        find.descendant(of: triggerFinder, matching: find.textContaining('▾')),
        findsNothing,
      );
      // Verify subtle hairline underline decoration on the trigger.
      final underlineBoxes = find
          .descendant(of: triggerFinder, matching: find.byType(DecoratedBox))
          .evaluate()
          .map((e) => e.widget as DecoratedBox)
          .where((box) {
            final dec = box.decoration;
            return dec is BoxDecoration &&
                dec.border is Border &&
                (dec.border! as Border).bottom.width > 0;
          })
          .toList();
      expect(underlineBoxes, isNotEmpty);

      await tester.ensureVisible(triggerFinder);
      await tester.pumpAndSettle();
      final triggerBox = tester.getRect(triggerFinder);
      final vernierBox = tester.getRect(
        find.byKey(const Key('vertical_glass_vernier')),
      );
      final lastLineBox = tester.getRect(
        find.text(SamplePassage.englishDefault.lines.last),
      );
      expect(triggerBox.width, greaterThanOrEqualTo(44.0));
      expect(triggerBox.height, greaterThanOrEqualTo(44.0));
      expect(triggerBox.top, greaterThanOrEqualTo(lastLineBox.bottom));
      expect(triggerBox.right, lessThanOrEqualTo(vernierBox.left));
      expect(
        find.byKey(const Key('reading_language_fallback_notice')),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);

      // 30-language picker sheet at 320dp @ 1.35x scrolls smoothly to 'lo'.
      String? picked30;
      await tester.pumpWidget(
        MediaQuery(
          key: const ValueKey('narrow_picker_30'),
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (context) => ElevatedButton(
                  onPressed: () => showReadingLanguagePickerSheet(
                    context: context,
                    palette: MorandiPalette.slateMist,
                    supportedLanguages: _voxcpm30,
                    activeLanguageCode: 'zh',
                    onSelectLanguage: (code) => picked30 = code,
                  ),
                  child: const Text('open_30'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_30'));
      await tester.pumpAndSettle();
      final loFinder = find.byKey(const ValueKey('reading_language_option_lo'));
      await tester.scrollUntilVisible(
        loFinder,
        240,
        scrollable: find.descendant(
          of: find.byKey(const Key('reading_language_list')),
          matching: find.byType(Scrollable),
        ),
      );
      await tester.tap(loFinder);
      await tester.pumpAndSettle();
      expect(picked30, 'lo');
      expect(tester.takeException(), isNull);

      // ModelInfoSheet (30 languages) at 320dp @ 1.35x.
      await tester.pumpWidget(
        MediaQuery(
          key: const ValueKey('narrow_info_30'),
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (context) => ElevatedButton(
                  onPressed: () => showModelInfoSheet(
                    context: context,
                    palette: MorandiPalette.slateMist,
                    voice: FakeVoicePlatformBridge.sampleSpeakers().first,
                    engineStatus: const EngineStatus(
                      ready: true,
                      modelName: 'voxcpm2.qtts',
                      supportedLanguages: _voxcpm30,
                      htpActive: true,
                    ),
                    capabilities: ModelCapabilities.resolve(
                      status: const EngineStatus(
                        ready: true,
                        modelName: 'voxcpm2.qtts',
                        supportedLanguages: _voxcpm30,
                        htpActive: true,
                      ),
                      voiceCount: 4,
                    ),
                  ),
                  child: const Text('open_info_30'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_info_30'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_info_languages_row')), findsOneWidget);
      expect(tester.takeException(), isNull);

      // ExcerptEditorSheet (RTL + fallback notice) at 320dp @ 1.35x.
      await tester.pumpWidget(
        MediaQuery(
          key: const ValueKey('narrow_excerpt_rtl'),
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (context) => ElevatedButton(
                  onPressed: () => showExcerptEditorSheet(
                    context: context,
                    palette: MorandiPalette.slateMist,
                    currentPassage: SamplePassage.forReadingLanguage('ar'),
                    supportedLanguages: _voxcpm30,
                    activeReadingLanguageCode: 'ar',
                    fallbackFromLanguageCode: 'th',
                    onSelectPassage: (_) {},
                  ),
                  child: const Text('open_excerpt_rtl'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_excerpt_rtl'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('excerpt_reading_language_fallback')), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    testWidgets('P2-2: ExcerptEditorSheet keeps focus when toggling RTL and syncs active passage bar', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => ElevatedButton(
                onPressed: () => showExcerptEditorSheet(
                  context: context,
                  palette: MorandiPalette.slateMist,
                  currentPassage: SamplePassage.englishDefault,
                  supportedLanguages: _voxcpm30,
                  activeReadingLanguageCode: 'en',
                  onSelectReadingLanguage: (_) {},
                  onSelectPassage: (_) {},
                ),
                child: const Text('open_focus'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.text('open_focus'));
      await tester.pumpAndSettle();

      // Focus input and type Arabic text -> flips to RTL without losing focus.
      final fieldFinder = find.byKey(const Key('custom_audition_text_field'));
      await tester.tap(fieldFinder);
      await tester.pumpAndSettle();
      final editableBefore = tester.state<EditableTextState>(
        find.descendant(of: fieldFinder, matching: find.byType(EditableText)),
      );
      expect(editableBefore.widget.focusNode.hasFocus, isTrue);

      await tester.enterText(fieldFinder, 'مرحبا');
      await tester.pumpAndSettle();
      final editableAfter = tester.state<EditableTextState>(
        find.descendant(of: fieldFinder, matching: find.byType(EditableText)),
      );
      expect(editableAfter.widget.focusNode.hasFocus, isTrue);
      final dirWidget = tester.widget<Directionality>(
        find.ancestor(of: fieldFinder, matching: find.byType(Directionality)).first,
      );
      expect(dirWidget.textDirection, TextDirection.rtl);

      // Switch reading language inside ExcerptEditorSheet -> active bar moves immediately.
      await tester.tap(find.byKey(const Key('excerpt_reading_language_row')));
      await tester.pumpAndSettle();
      final jaOption = find.byKey(const ValueKey('reading_language_option_ja'));
      await tester.scrollUntilVisible(
        jaOption,
        240,
        scrollable: find.descendant(
          of: find.byKey(const Key('reading_language_list')),
          matching: find.byType(Scrollable),
        ),
      );
      await tester.tap(jaOption);
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('passage_active_bar_registry_ja')), findsOneWidget);
      expect(find.byKey(const ValueKey('passage_active_bar_harbor_dawn')), findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets('P2-1: unlisted future language shows custom hint instead of fake English passage', (
      tester,
    ) async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        defaultVoiceId: 'v1',
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'v1',
            'display_name': 'Future Voice',
            'language_tag': 'uk-UA',
          }),
        ],
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'future.qtts',
          supportedLanguages: ['uk'],
        ),
      );

      await tester.pumpWidget(BellbirdApp(bridge: fake));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('unlisted_language_custom_hint')), findsOneWidget);
      expect(find.byKey(const Key('unlisted_language_custom_action')), findsOneWidget);
      final ukTriggerBox = tester.getRect(
        find.byKey(const Key('reading_language_trigger')),
      );
      expect(ukTriggerBox.width, greaterThanOrEqualTo(44.0));
      expect(ukTriggerBox.height, greaterThanOrEqualTo(44.0));

      await tester.tap(find.byKey(const Key('unlisted_language_custom_action')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('excerpt_unlisted_language_hint')), findsOneWidget);
      expect(find.byKey(const ValueKey('passage_lang_unlisted_uk')), findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets('P1-1: open ExcerptEditorSheet auto-closes when active model hot-switches', (
      tester,
    ) async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      await tester.pumpWidget(BellbirdApp(bridge: fake));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('excerpt_reading_language_row')), findsOneWidget);

      // Simulate hot-switch to Ming 3.0 via resume lifecycle check.
      fake.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        supportedLanguages: _ming7,
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('excerpt_reading_language_row')), findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets('P1-1 R3: nested ExcerptEditorSheet + ReadingLanguagePickerSheet both auto-close on hot-switch', (
      tester,
    ) async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      await tester.pumpWidget(BellbirdApp(bridge: fake));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('excerpt_reading_language_row')), findsOneWidget);

      await tester.tap(find.byKey(const Key('excerpt_reading_language_row')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('reading_language_picker_sheet')), findsOneWidget);

      // Hot-switch VoxCPM2 -> Ming 3.0 while nested picker sits above editor sheet.
      fake.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        supportedLanguages: _ming7,
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('reading_language_picker_sheet')), findsNothing);
      expect(find.byKey(const Key('excerpt_reading_language_row')), findsNothing);
      expect(find.byKey(const Key('reading_language_trigger')), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    testWidgets('P1-1 R4: hot-switch triggered before first frame of nested picker closes both sheets', (
      tester,
    ) async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      await tester.pumpWidget(BellbirdApp(bridge: fake));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('excerpt_reading_language_row')), findsOneWidget);

      // Tap to open nested ReadingLanguagePickerSheet, then hot-switch BEFORE first pump().
      await tester.tap(find.byKey(const Key('excerpt_reading_language_row')));
      fake.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        supportedLanguages: _ming7,
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('reading_language_picker_sheet')), findsNothing);
      expect(find.byKey(const Key('excerpt_reading_language_row')), findsNothing);
      expect(find.byKey(const Key('reading_language_trigger')), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    test('P1-2 R4: pending selectVoice across ready->ready reloadVoices returns blocked and cannot overwrite new model', () async {
      final gate = Completer<void>();
      final fake = _GatedVoiceBridge(
        gate: gate,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      final voxTargetVoice = fake.voices!.last;
      final selectFuture = ctrl.selectVoice(voxTargetVoice, fromSheet: true);

      // Hot-reload to Ming 3.0 (ready -> ready) while Vox selectVoice is in flight.
      final mingVoice = VoiceItem.fromJson(const {
        'voice_id': 'ming_default',
        'display_name': '灵小柔',
        'language_tag': 'zh-CN',
      });
      fake.voices = [mingVoice];
      fake.defaultVoiceId = 'ming_default';
      fake.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        supportedLanguages: _ming7,
      );
      await ctrl.reloadVoices();
      expect(ctrl.currentVoice, mingVoice);

      gate.complete();
      final outcome = await selectFuture;
      await Future<void>.delayed(Duration.zero);

      expect(outcome, VoiceSelectOutcome.blocked);
      expect(ctrl.currentVoice, mingVoice);
      expect(fake.starts, 0);
    });

    test('P1-2 R4: pending selectVoice invalidated by selectPassage returns blocked and cannot restart playback', () async {
      final gate = Completer<void>();
      final fake = _GatedVoiceBridge(
        gate: gate,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      final initialVoice = ctrl.currentVoice;
      final targetVoice = fake.voices!.last;
      final selectFuture = ctrl.selectVoice(targetVoice, fromSheet: true);

      ctrl.selectPassage(SamplePassage.englishDefault);
      await Future<void>.delayed(Duration.zero);
      expect(fake.starts, 1);
      final enText = fake.lastPreviewText;

      gate.complete();
      final outcome = await selectFuture;
      await Future<void>.delayed(Duration.zero);

      expect(outcome, VoiceSelectOutcome.blocked);
      expect(fake.starts, 1);
      expect(ctrl.currentVoice, initialVoice);
      expect(fake.lastPreviewText, enText);
    });

    test('P1-2 R3: delayed selectVoice returns blocked and cannot override manual playback after selectReadingLanguage', () async {
      final gate = Completer<void>();
      final fake = _GatedVoiceBridge(
        gate: gate,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      final initialVoice = ctrl.currentVoice;
      final targetVoice = fake.voices!.last;
      final selectFuture = ctrl.selectVoice(targetVoice, fromSheet: true);
      await ctrl.selectReadingLanguage('ja');
      await ctrl.startPreview(startProgress: 0.0);
      expect(fake.starts, 1);
      final jaText = fake.lastPreviewText;

      gate.complete();
      final outcome = await selectFuture;
      await Future<void>.delayed(Duration.zero);

      expect(outcome, VoiceSelectOutcome.blocked);
      expect(fake.starts, 1);
      expect(ctrl.currentVoice, initialVoice);
      expect(ctrl.readingLanguage.activeCode, 'ja');
      expect(fake.lastPreviewText, jaText);
    });

    test('P1-2 R3: hot-switch language fallback resets progress, retryProgress, and scrubProgress', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: true,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'th',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      await ctrl.startPreview(startProgress: 0.55);
      ctrl.updateScrub(0.6);
      fake.emit(completed: false, htpActive: true);
      await Future<void>.delayed(Duration.zero);

      // Hot-switch to Ming 3.0 (no Thai -> falls back to English).
      fake.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        supportedLanguages: _ming7,
      );
      await ctrl.reloadVoices();

      expect(ctrl.readingLanguage.activeCode, 'en');
      expect(ctrl.readingLanguage.didFallback, isTrue);
      expect(ctrl.progress, 0.0);
      expect(ctrl.scrubProgress, isNull);

      await ctrl.togglePlayPause();
      expect(fake.lastStart, 0.0);
      expect(ctrl.passage.languageCode, 'en');
    });

    test('P1-2 R3: selectReadingLanguage recovers PreviewPhase.failed back to ready', () async {
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          supportedLanguages: _voxcpm30,
        ),
      );
      final ctrl = HomePlaybackController(
        bridge: fake,
        roleApi: null,
        resolveSystemLanguageCode: () => 'zh',
      );
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      await ctrl.startPreview(startProgress: 0.0);
      fake.emit(failed: true);
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.phase, PreviewPhase.failed);

      await ctrl.selectReadingLanguage('ja');
      expect(ctrl.phase, PreviewPhase.ready);
      expect(ctrl.readingLanguage.activeCode, 'ja');
    });

    for (final code in ['ar', 'he']) {
      testWidgets(
        'P2-3 R3: 320dp @ 1.35x $code RTL text clears VerticalGlassVernier before and after scroll',
        (tester) async {
          tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
          tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
          tester.view.physicalSize = const Size(640, 1280);
          tester.view.devicePixelRatio = 2.0;
          addTearDown(() {
            tester.platformDispatcher.clearLocalesTestValue();
            tester.platformDispatcher.clearLocaleTestValue();
            tester.view.reset();
          });

          final fake = FakeVoicePlatformBridge(
            autoPlay: false,
            engineStatus: const EngineStatus(
              ready: true,
              engineGeneration: 1,
              modelName: 'voxcpm2.qtts',
              supportedLanguages: _voxcpm30,
              htpActive: true,
            ),
          );

          await tester.pumpWidget(
            MediaQuery(
              key: ValueKey('rtl_geom_$code'),
              data: const MediaQueryData(
                size: Size(320, 640),
                padding: EdgeInsets.only(top: 40, bottom: 24),
                textScaler: TextScaler.linear(1.35),
              ),
              child: BellbirdApp(bridge: fake),
            ),
          );
          await tester.pumpAndSettle();

          final triggerFinder = find.byKey(
            const Key('reading_language_trigger'),
          );
          await tester.ensureVisible(triggerFinder);
          await tester.pumpAndSettle();
          await tester.tap(triggerFinder);
          await tester.pumpAndSettle();
          final optFinder = find.byKey(ValueKey('reading_language_option_$code'));
          await tester.scrollUntilVisible(
            optFinder,
            240,
            scrollable: find.descendant(
              of: find.byKey(const Key('reading_language_list')),
              matching: find.byType(Scrollable),
            ),
          );
          await tester.tap(optFinder);
          await tester.pumpAndSettle();

          void assertClearOfVernier(String phase) {
            final stageFinder = find.byType(BraunScriptStage);
            expect(
              tester.widget<BraunScriptStage>(stageFinder).textDirection,
              TextDirection.rtl,
              reason: '$code stage must be RTL ($phase)',
            );
            final stageDir = tester.widget<Directionality>(
              find
                  .descendant(
                    of: stageFinder,
                    matching: find.byType(Directionality),
                  )
                  .first,
            );
            expect(
              stageDir.textDirection,
              TextDirection.rtl,
              reason: '$code Directionality must be RTL ($phase)',
            );
            final vernierRect = tester.getRect(
              find.byKey(const Key('vertical_glass_vernier')),
            );
            final stageRect = tester.getRect(stageFinder);
            final textFinders = find.descendant(
              of: stageFinder,
              matching: find.byType(Text),
            );
            var checked = 0;
            for (final element in textFinders.evaluate()) {
              final box = element.renderObject as RenderBox?;
              if (box == null || !box.hasSize) continue;
              final rect = box.localToGlobal(Offset.zero) & box.size;
              if (rect.bottom <= stageRect.top || rect.top >= stageRect.bottom) {
                continue;
              }
              expect(
                rect.right,
                lessThanOrEqualTo(vernierRect.left),
                reason:
                    '$code text "$element" overlaps vernier ($phase): '
                    'textRect=$rect vernierRect=$vernierRect',
              );
              checked++;
            }
            expect(checked, greaterThan(0), reason: '$code had no visible text ($phase)');
            expect(tester.takeException(), isNull, reason: '$code overflow ($phase)');
          }

          assertClearOfVernier('before scroll');

          final stageScrollable = find.descendant(
            of: find.byType(BraunScriptStage),
            matching: find.byType(Scrollable),
          );
          await tester.drag(stageScrollable, const Offset(0, -140));
          await tester.pumpAndSettle();

          assertClearOfVernier('after scroll');
        },
      );
    }
  });
}

class _GatedVoiceBridge extends FakeVoicePlatformBridge {
  _GatedVoiceBridge({
    required this.gate,
    required super.engineStatus,
  }) : super(
         autoPlay: false,
         voices: FakeVoicePlatformBridge.sampleSpeakers(),
       );

  final Completer<void> gate;

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    await gate.future;
    await super.setDefaultVoiceId(voiceId);
  }
}
