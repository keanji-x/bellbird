import 'dart:async';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

const _defaultCaps = MusicCapabilities(
  capacity: 3072,
  windowFrames: 256,
  windowOverlapFrames: 16,
  windowStrideFrames: 240,
  recommendedSegmentMs: 29440,
  maxDurationMs: 115840,
  promptMaxTokens: 256,
  lyricsMaxTokens: 384,
  textBudgetTokens: 510,
  usesNpuDecoder: true,
  supportsIntraSongStreaming: true,
);

String _repeatChars(String ch, int count) => List.filled(count, ch).join();

EngineStatus _musicEngineStatus() => const EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

Widget _testApp({
  required AppLanguageController lang,
  required Widget home,
  double textScale = 1.0,
}) {
  return AppLanguageScope(
    controller: lang,
    child: ListenableBuilder(
      listenable: lang,
      builder: (context, _) => MaterialApp(
        locale: lang.localeOverride,
        supportedLocales: AppStrings.supportedLocales,
        localizationsDelegates: AppStrings.localizationsDelegates,
        builder: (ctx, child) => MediaQuery(
          data: MediaQuery.of(ctx).copyWith(
            textScaler: TextScaler.linear(textScale),
          ),
          child: child!,
        ),
        home: home,
      ),
    ),
  );
}

void main() {
  group('MusicPromptCompiler prompt & combined text budgets', () {
    test('estimatePromptTokens returns 0 for blank and includes envelope for text', () {
      expect(MusicPromptCompiler.estimatePromptTokens(''), 0);
      expect(MusicPromptCompiler.estimatePromptTokens('   \n  '), 0);

      final shortEst = MusicPromptCompiler.estimatePromptTokens('warm piano, instrumental');
      expect(shortEst, greaterThan(48));
      expect(shortEst, lessThan(MusicPromptCompiler.defaultPromptMaxTokens));

      final cjk200 = _repeatChars('暖', 200);
      expect(MusicPromptCompiler.estimatePromptTokens(cjk200), 248);

      final withPunct = '$cjk200,.;:!?';
      expect(MusicPromptCompiler.estimatePromptTokens(withPunct), 250);
    });

    test('uses default 256/510 limits when capabilities are null or non-positive', () {
      const zeroCaps = MusicCapabilities(
        capacity: 2048,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 60000,
        promptMaxTokens: 0,
        lyricsMaxTokens: 0,
        textBudgetTokens: 0,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );

      for (final caps in <MusicCapabilities?>[null, zeroCaps]) {
        final plan = MusicPromptCompiler.compile(
          stationId: 'lofi_piano',
          baseCaption: 'warm upright piano',
          bpm: 84,
          seed: 1,
          capabilities: caps,
        );
        expect(plan.promptTokenLimit, MusicPromptCompiler.defaultPromptMaxTokens);
        expect(plan.textBudgetLimit, MusicPromptCompiler.defaultTextBudgetTokens);
        expect(plan.estimatedLyricTokens, 0);
        expect(
          plan.combinedTextTokens,
          plan.estimatedPromptTokens +
              MusicPromptCompiler.defaultInstrumentalLyricTokens,
        );
        expect(plan.exceedsPromptCapacity, isFalse);
        expect(plan.exceedsTextBudget, isFalse);
      }
    });

    test('honors custom MusicCapabilities limits and never truncates caption or lyrics', () {
      final longCaption = _repeatChars('风', 220);
      final plan = MusicPromptCompiler.compile(
        stationId: 'rainy_jazz',
        baseCaption: longCaption,
        bpm: 92,
        seed: 2,
        capabilities: _defaultCaps,
      );
      expect(plan.estimatedPromptTokens, greaterThan(256));
      expect(plan.promptTokenLimit, 256);
      expect(plan.exceedsPromptCapacity, isTrue);
      expect(plan.compiledCaption, contains(longCaption));

      const tightCaps = MusicCapabilities(
        capacity: 2048,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 60000,
        promptMaxTokens: 90,
        lyricsMaxTokens: 384,
        textBudgetTokens: 120,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );
      final tightPlan = MusicPromptCompiler.compile(
        stationId: 'rainy_jazz',
        baseCaption: _repeatChars('雨', 50),
        bpm: 92,
        seed: 2,
        capabilities: tightCaps,
      );
      expect(tightPlan.promptTokenLimit, 90);
      expect(tightPlan.textBudgetLimit, 120);
      expect(tightPlan.exceedsPromptCapacity, isTrue);
      expect(tightPlan.exceedsTextBudget, isFalse);
    });

    test('flags exceedsTextBudget when prompt and lyrics fit individually but exceed 510 combined', () {
      final caption = _repeatChars('月', 160);
      final lyrics = _repeatChars('星', 320);
      final plan = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: caption,
        bpm: 88,
        seed: 3,
        lyrics: lyrics,
        capabilities: _defaultCaps,
      );
      expect(plan.estimatedPromptTokens, lessThanOrEqualTo(_defaultCaps.promptMaxTokens));
      expect(plan.exceedsPromptCapacity, isFalse);
      expect(plan.estimatedLyricTokens, lessThanOrEqualTo(_defaultCaps.lyricsMaxTokens));
      expect(plan.exceedsLyricCapacity, isFalse);
      expect(
        plan.combinedTextTokens,
        plan.estimatedPromptTokens + plan.estimatedLyricTokens,
      );
      expect(plan.combinedTextTokens, greaterThan(_defaultCaps.textBudgetTokens));
      expect(plan.exceedsTextBudget, isTrue);
      expect(plan.compiledLyrics, lyrics);
      expect(plan.compiledCaption, contains(caption));
    });

    test('MusicTrackPlan equality and hashCode include prompt and combined budget fields', () {
      final base = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: 'warm piano',
        bpm: 84,
        seed: 9,
        capabilities: _defaultCaps,
      );
      final same = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: 'warm piano',
        bpm: 84,
        seed: 9,
        capabilities: _defaultCaps,
      );
      expect(same, equals(base));
      expect(same.hashCode, base.hashCode);

      const altCaps = MusicCapabilities(
        capacity: 3072,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 115840,
        promptMaxTokens: 128,
        lyricsMaxTokens: 384,
        textBudgetTokens: 256,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );
      final diffLimit = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: 'warm piano',
        bpm: 84,
        seed: 9,
        capabilities: altCaps,
      );
      expect(diffLimit, isNot(equals(base)));
    });

    test('instrumental counts defaultInstrumentalLyricTokens toward combined text budget', () {
      final caption = _repeatChars('琴', 8);
      final expectedPrompt = MusicPromptCompiler.estimatePromptTokens(
        '$caption, instrumental',
      );
      final smallCaps = MusicCapabilities(
        capacity: 2048,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 60000,
        promptMaxTokens: 256,
        lyricsMaxTokens: 384,
        textBudgetTokens: expectedPrompt + 10,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );

      final plan = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: caption,
        bpm: 84,
        seed: 4,
        capabilities: smallCaps,
      );
      expect(plan.isVocal, isFalse);
      expect(plan.estimatedLyricTokens, 0);
      expect(plan.exceedsPromptCapacity, isFalse);
      expect(
        plan.combinedTextTokens,
        expectedPrompt + MusicPromptCompiler.defaultInstrumentalLyricTokens,
      );
      expect(plan.exceedsTextBudget, isTrue);
    });

    test('single-side truncation prevents false exceedsTextBudget when capped sum fits', () {
      final longCaption = _repeatChars('海', 240);
      final shortLyrics = _repeatChars('风', 84);
      final plan = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: longCaption,
        bpm: 92,
        seed: 5,
        lyrics: shortLyrics,
        capabilities: _defaultCaps,
      );
      expect(plan.estimatedPromptTokens, greaterThan(256));
      expect(plan.exceedsPromptCapacity, isTrue);
      expect(plan.exceedsLyricCapacity, isFalse);
      expect(plan.combinedTextTokens, 256 + plan.estimatedLyricTokens);
      expect(plan.combinedTextTokens, lessThanOrEqualTo(510));
      expect(plan.exceedsTextBudget, isFalse);

      // When textBudgetLimit - minSideTokens < promptMaxTokens, effective limit
      // triggers exceedsPromptCapacity while preserving declared promptTokenLimit.
      const narrowBudgetCaps = MusicCapabilities(
        capacity: 2048,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 60000,
        promptMaxTokens: 256,
        lyricsMaxTokens: 384,
        textBudgetTokens: 100,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );
      final tightEffective = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: _repeatChars('雨', 60),
        bpm: 92,
        seed: 6,
        capabilities: narrowBudgetCaps,
      );
      expect(tightEffective.promptTokenLimit, 256);
      expect(tightEffective.exceedsPromptCapacity, isTrue);
    });
  });

  group('RadioTuneSheet prompt budget warning UI', () {
    testWidgets('shows non-blocking warning on long caption and hides when shortened', (tester) async {
      final lang = AppLanguageController(AppLanguage.zh);
      final pal = MorandiPalette.slateMist;
      MusicTuneConfig? appliedTune;

      await tester.pumpWidget(
        _testApp(
          lang: lang,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_tune'),
                onPressed: () async {
                  appliedTune = await showRadioTuneSheet(
                    context: ctx,
                    palette: pal,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    languageController: lang,
                    hooks: const RadioComposerHooks(capabilities: _defaultCaps),
                  );
                },
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.byKey(const Key('open_tune')));
      await tester.pumpAndSettle();

      final warnFinder = find.byKey(const Key('radio_tune_prompt_budget_warning'));
      expect(warnFinder, findsNothing);

      final longCaption = _repeatChars('海', 220);
      await tester.enterText(
        find.byKey(const Key('radio_tune_caption_field')),
        longCaption,
      );
      await tester.pump();

      expect(warnFinder, findsOneWidget);
      final warnText = tester.widget<Text>(warnFinder);
      expect(warnText.data, '声音描述偏长，生成时可能被截断');
      expect(warnText.style?.color, pal.warning);
      expect(warnText.style?.fontSize, 12);
      expect(warnText.maxLines, 2);
      expect(warnText.overflow, TextOverflow.ellipsis);

      // Shortening hides warning again.
      await tester.enterText(
        find.byKey(const Key('radio_tune_caption_field')),
        '温暖钢琴',
      );
      await tester.pump();
      expect(warnFinder, findsNothing);

      // Re-entering long caption and applying preserves full untruncated input.
      await tester.enterText(
        find.byKey(const Key('radio_tune_caption_field')),
        longCaption,
      );
      await tester.pump();
      expect(warnFinder, findsOneWidget);

      await tester.ensureVisible(find.byKey(const Key('radio_tune_apply_btn')));
      await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
      await tester.pumpAndSettle();
      expect(appliedTune?.customCaption, longCaption);
      expect(tester.takeException(), isNull);
    });

    testWidgets('shows combined budget warning when short caption plus long lyrics exceed 510', (tester) async {
      final lang = AppLanguageController(AppLanguage.en);
      final pal = MorandiPalette.slateMist;
      final lyrics = _repeatChars('夜', 320);
      final caption = _repeatChars('雾', 160);

      await tester.pumpWidget(
        _testApp(
          lang: lang,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_tune'),
                onPressed: () => showRadioTuneSheet(
                  context: ctx,
                  palette: pal,
                  currentTune: MusicTuneConfig(
                    presetId: 'lofi_piano',
                    customCaption: caption,
                    customLyrics: lyrics,
                  ),
                  languageController: lang,
                  hooks: const RadioComposerHooks(capabilities: _defaultCaps),
                ),
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.byKey(const Key('open_tune')));
      await tester.pumpAndSettle();

      final warnFinder = find.byKey(const Key('radio_tune_prompt_budget_warning'));
      expect(warnFinder, findsOneWidget);
      final warnText = tester.widget<Text>(warnFinder);
      expect(
        warnText.data,
        'Description and lyrics exceed the combined limit and may be trimmed',
      );
      expect(warnText.style?.color, pal.warning);
      expect(tester.takeException(), isNull);
    });

    testWidgets('320x640 @ 1.35x renders prompt warning with zero overflow', (tester) async {
      tester.view.physicalSize = const Size(320, 640);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      for (final appLang in [
        AppLanguage.zh,
        AppLanguage.en,
        AppLanguage.es,
        AppLanguage.th,
      ]) {
        final lang = AppLanguageController(appLang);
        await tester.pumpWidget(
          _testApp(
            lang: lang,
            textScale: 1.35,
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    currentTune: MusicTuneConfig(
                      presetId: 'lofi_piano',
                      customCaption: _repeatChars('风', 220),
                    ),
                    languageController: lang,
                    hooks: const RadioComposerHooks(capabilities: _defaultCaps),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_tune_prompt_budget_warning')),
          findsOneWidget,
          reason: 'prompt warning lang=$appLang',
        );
        expect(tester.takeException(), isNull, reason: 'prompt lang=$appLang');
        Navigator.of(tester.element(find.byKey(const Key('radio_tune_sheet'))))
            .pop();
        await tester.pumpAndSettle();

        // Combined budget warning also fits cleanly without overflow.
        await tester.pumpWidget(
          _testApp(
            lang: lang,
            textScale: 1.35,
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_combined'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    currentTune: MusicTuneConfig(
                      presetId: 'lofi_piano',
                      customCaption: _repeatChars('雾', 160),
                      customLyrics: _repeatChars('夜', 320),
                    ),
                    languageController: lang,
                    hooks: const RadioComposerHooks(capabilities: _defaultCaps),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_tune_combined')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_tune_prompt_budget_warning')),
          findsOneWidget,
          reason: 'combined warning lang=$appLang',
        );
        expect(tester.takeException(), isNull, reason: 'combined lang=$appLang');
        Navigator.of(tester.element(find.byKey(const Key('radio_tune_sheet'))))
            .pop();
        await tester.pumpAndSettle();
      }
    });
  });

  group('InfinityFmFlowCoordinator combined budget wiring', () {
    testWidgets('forwards capabilities to tune sheet and flags combined budget in lyric sheet', (tester) async {
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: _musicEngineStatus(),
      )..musicCapabilities = _defaultCaps;
      final ctrl = MusicRadioController(bridge: bridge);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Save a 160-CJK custom caption so prompt alone fits (<= 256) while
      // prompt + 320-CJK lyrics (<= 384) exceeds combined 510 budget.
      await ctrl.applyTune(
        MusicTuneConfig(
          presetId: 'lofi_piano',
          customCaption: _repeatChars('月', 160),
        ),
        startImmediately: false,
      );

      final lang = AppLanguageController(AppLanguage.zh);
      late BuildContext savedCtx;
      final coordinator = InfinityFmFlowCoordinator(
        controller: ctrl,
        bridge: bridge,
        isMounted: () => true,
        getContext: () => savedCtx,
        getLanguageController: () => lang,
        showSnack: (_) {},
      );
      addTearDown(coordinator.dispose);

      await tester.pumpWidget(
        _testApp(
          lang: lang,
          home: Scaffold(
            body: ListenableBuilder(
              listenable: ctrl,
              builder: (ctx, _) {
                savedCtx = ctx;
                final ws = InfinityFmWorkspace(
                  controller: ctrl,
                  onOpenTune: coordinator.openTuneSheet,
                  onOpenLibrary: coordinator.openLibrarySheet,
                  onOpenBandDirectory: coordinator.openBandDirectory,
                  onSaveFavorite: () => unawaited(coordinator.saveCurrentClip()),
                );
                return ws.buildCanvas(ctx, ctrl.palette);
              },
            ),
          ),
        ),
      );

      unawaited(coordinator.openWriteSongSheet());
      await tester.pumpAndSettle();

      final verseField = find.byKey(const Key('stationery_block_field_0'));
      await tester.enterText(verseField, _repeatChars('星', 320));
      await tester.pump();

      final estFinder = find.byKey(const Key('lyric_duration_estimate'));
      expect(estFinder, findsOneWidget);
      final combinedText = tester.widget<Text>(estFinder);
      expect(combinedText.data, contains('描述与词量偏长'));
      expect(combinedText.style?.color, ctrl.palette.warning);

      // Crossing lyricsMaxTokens switches to lyrics-over-capacity label.
      await tester.enterText(verseField, _repeatChars('星', 400));
      await tester.pump();
      final lyricOverText = tester.widget<Text>(estFinder);
      expect(lyricOverText.data, contains('词量偏长'));
      expect(lyricOverText.data, isNot(contains('描述与词量偏长')));
      expect(lyricOverText.style?.color, ctrl.palette.warning);

      // Close write-song sheet (discard) and verify openTuneSheet forwards custom capabilities.
      await tester.tap(find.byIcon(Icons.close_rounded).first);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
      await tester.pumpAndSettle();

      bridge.musicCapabilities = const MusicCapabilities(
        capacity: 3072,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 115840,
        promptMaxTokens: 100,
        lyricsMaxTokens: 384,
        textBudgetTokens: 510,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );
      ctrl.deactivate();
      await ctrl.activate();
      expect(ctrl.capabilities.promptMaxTokens, 100);
      await ctrl.applyTune(
        MusicTuneConfig(
          presetId: 'lofi_piano',
          customCaption: _repeatChars('月', 160),
        ),
        startImmediately: false,
      );
      await tester.pumpAndSettle();

      unawaited(coordinator.openTuneSheet());
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('radio_tune_prompt_budget_warning')),
        findsOneWidget,
      );
      expect(find.text('声音描述偏长，生成时可能被截断'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    testWidgets(
      'embedded stationery sheet uses unsaved draft caption (both newly typed and cleared)',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        )..musicCapabilities = _defaultCaps;
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _testApp(
            lang: lang,
            home: Scaffold(
              body: ListenableBuilder(
                listenable: ctrl,
                builder: (ctx, _) {
                  savedCtx = ctx;
                  final ws = InfinityFmWorkspace(
                    controller: ctrl,
                    onOpenTune: coordinator.openTuneSheet,
                    onOpenLibrary: coordinator.openLibrarySheet,
                    onOpenBandDirectory: coordinator.openBandDirectory,
                    onSaveFavorite: () => unawaited(coordinator.saveCurrentClip()),
                  );
                  return ws.buildCanvas(ctx, ctrl.palette);
                },
              ),
            ),
          ),
        );

        // Case 1: Saved tune has NO custom caption; user types a 160-CJK draft
        // caption in RadioTuneSheet WITHOUT applying, then opens stationery.
        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          _repeatChars('月', 160),
        );
        await tester.pump();
        await tester.ensureVisible(
          find.byKey(const Key('radio_open_stationery_btn')),
        );
        await tester.tap(find.byKey(const Key('radio_open_stationery_btn')));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          _repeatChars('星', 320),
        );
        await tester.pump();
        final estFinder = find.byKey(const Key('lyric_duration_estimate'));
        expect(estFinder, findsOneWidget);
        expect(tester.widget<Text>(estFinder).data, contains('描述与词量偏长'));
        expect(tester.widget<Text>(estFinder).style?.color, ctrl.palette.warning);

        // Close stationery (discard) and close tune sheet.
        await tester.tap(
          find.descendant(
            of: find.byKey(const Key('lyric_stationery_sheet')),
            matching: find.byIcon(Icons.close_rounded),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();
        Navigator.of(tester.element(find.byKey(const Key('radio_tune_sheet'))))
            .pop();
        await tester.pumpAndSettle();

        // Case 2: Saved tune HAS a 160-CJK custom caption; user clears it in
        // RadioTuneSheet WITHOUT applying, then opens stationery -> no warning.
        await ctrl.applyTune(
          MusicTuneConfig(
            presetId: 'lofi_piano',
            customCaption: _repeatChars('月', 160),
          ),
          startImmediately: false,
        );
        await tester.pumpAndSettle();

        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          '',
        );
        await tester.pump();
        await tester.ensureVisible(
          find.byKey(const Key('radio_open_stationery_btn')),
        );
        await tester.tap(find.byKey(const Key('radio_open_stationery_btn')));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          _repeatChars('星', 320),
        );
        await tester.pump();
        expect(estFinder, findsOneWidget);
        final clearedText = tester.widget<Text>(estFinder);
        expect(clearedText.data, isNot(contains('描述与词量偏长')));
        expect(clearedText.style?.color, ctrl.palette.iconMuted);
        expect(tester.takeException(), isNull);
      },
    );
  });
}
