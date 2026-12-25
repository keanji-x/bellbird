import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/features/infinity_fm/player/braun_radio_tune_choreography.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/studio/lyric_stationery_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

Widget _app({
  required Widget home,
  Locale locale = const Locale('zh', 'CN'),
  double textScale = 1.0,
  EdgeInsets viewInsets = EdgeInsets.zero,
  bool disableAnimations = false,
}) {
  return MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    builder: (context, child) {
      final media = MediaQuery.of(context).copyWith(
        textScaler: TextScaler.linear(textScale),
        viewInsets: viewInsets,
        disableAnimations: disableAnimations,
      );
      return MediaQuery(data: media, child: child!);
    },
    home: home,
  );
}

void main() {
  group('Composer alignment, shell palette lock, BPM wheel & CTA cleanup', () {
    testWidgets(
      'top actions, + new station, and BPM auto/reset labels align flush to the right margin',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: FmStation.byId('lofi_piano').palette,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    hooks: RadioComposerHooks(onImportPoster: () {}),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();

        final sheetRect = tester.getRect(find.byKey(const Key('radio_tune_sheet')));
        final scanRect = tester.getRect(
          find.byKey(const Key('radio_tune_import_poster_btn')),
        );
        final closeRect = tester.getRect(
          find.descendant(
            of: find.byKey(const Key('radio_tune_sheet')),
            matching: find.byIcon(Icons.close_rounded),
          ),
        );
        final addStationRect = tester.getRect(
          find.byKey(const Key('radio_add_station_btn')),
        );
        final bpmAutoRect = tester.getRect(
          find.byKey(const Key('radio_tune_bpm_auto')),
        );

        // Must hug the right edge cleanly (never floating near the 50% midline).
        expect(sheetRect.right - closeRect.right, inInclusiveRange(0, 26));
        expect(closeRect.left - scanRect.right, lessThanOrEqualTo(16));
        expect(sheetRect.right - addStationRect.right, inInclusiveRange(18, 22));
        expect(sheetRect.right - bpmAutoRect.right, inInclusiveRange(18, 22));
        expect(addStationRect.right, greaterThan(sheetRect.width * 0.85));
        expect(bpmAutoRect.right, greaterThan(sheetRect.width * 0.85));
      },
    );

    testWidgets(
      'sliding FM ruler across light stations keeps drawer shell locked and updates preview swatch',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final darkPal = FmStation.byId('lofi_piano').palette;
        final folkPal = FmStation.byId('morning_folk').palette;
        final porcelainPal = FmStation.byId('focus_ambient').palette;

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: darkPal,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();

        Color currentSheetColor() {
          final scaffold = tester.widget<BraunSheetScaffold>(
            find.byKey(const Key('radio_tune_sheet')),
          );
          return scaffold.palette.sheetBackground;
        }

        expect(currentSheetColor(), equals(darkPal.sheetBackground));

        // Tap morning_folk (95.2 MHz, light aluminum).
        final ruler = find.byKey(const Key('radio_fm_ruler'));
        final rulerRect = tester.getRect(ruler);
        final folkX =
            rulerRect.left + 8.0 + (rulerRect.width - 16.0) * ((95.2 - 88.0) / 20.0);
        await tester.tapAt(Offset(folkX, rulerRect.center.dy));
        await tester.pumpAndSettle();

        expect(currentSheetColor(), equals(darkPal.sheetBackground));
        final folkSwatch = tester.widget<Container>(
          find.byKey(const Key('radio_station_preview_swatch')),
        );
        final folkDeco = folkSwatch.decoration! as BoxDecoration;
        expect(folkDeco.color, equals(folkPal.surfaceTop));
        expect(folkDeco.border, isNotNull);

        // Tap focus_ambient (98.6 MHz, light celadon porcelain).
        final porcelainX =
            rulerRect.left + 8.0 + (rulerRect.width - 16.0) * ((98.6 - 88.0) / 20.0);
        await tester.tapAt(Offset(porcelainX, rulerRect.center.dy));
        await tester.pumpAndSettle();

        expect(currentSheetColor(), equals(darkPal.sheetBackground));
        final porcelainSwatch = tester.widget<Container>(
          find.byKey(const Key('radio_station_preview_swatch')),
        );
        final porcelainDeco = porcelainSwatch.decoration! as BoxDecoration;
        expect(porcelainDeco.color, equals(porcelainPal.surfaceTop));
        expect(porcelainDeco.border, isNotNull);
      },
    );

    testWidgets(
      'frameless BPM wheel drags, tap-steps, and resets to channel default',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        MusicTuneConfig? applied;
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune'),
                  onPressed: () async {
                    applied = await showRadioTuneSheet(
                      context: ctx,
                      palette: FmStation.byId('lofi_piano').palette,
                      currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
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

        expect(find.text('自动 · 沿用频道'), findsOneWidget);
        final bpmWheel = find.byKey(const Key('radio_bpm_ruler'));
        final wheelWidget = tester.widget<BraunBpmRuler>(bpmWheel);
        expect(wheelWidget.bpm, equals(84));

        // Drag left (+BPM).
        await tester.drag(bpmWheel, const Offset(-60, 0));
        await tester.pumpAndSettle();
        expect(find.text('恢复默认 ›'), findsOneWidget);
        final afterDrag = tester.widget<BraunBpmRuler>(bpmWheel).bpm;
        expect(afterDrag, greaterThan(84));

        // Tap right edge (+2 BPM) and left edge (-2 BPM).
        final rect = tester.getRect(bpmWheel);
        await tester.tapAt(Offset(rect.right - 20, rect.center.dy));
        await tester.pumpAndSettle();
        expect(tester.widget<BraunBpmRuler>(bpmWheel).bpm, equals(afterDrag + 2));

        await tester.tapAt(Offset(rect.left + 20, rect.center.dy));
        await tester.pumpAndSettle();
        expect(tester.widget<BraunBpmRuler>(bpmWheel).bpm, equals(afterDrag));

        // Reset back to auto.
        await tester.tap(find.byKey(const Key('radio_tune_bpm_auto')));
        await tester.pumpAndSettle();
        expect(find.text('自动 · 沿用频道'), findsOneWidget);
        expect(tester.widget<BraunBpmRuler>(bpmWheel).bpm, equals(84));

        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(applied, isNotNull);
        expect(applied!.bpm, isNull);
      },
    );

    testWidgets(
      'composer removes inline probe button/readout and uses 应用并播放 CTA',
      (tester) async {
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    currentTune: const MusicTuneConfig(),
                    hooks: RadioComposerHooks(
                      probeRecords: const {
                        MusicRenderMode.extreme: MusicQualityProbeRecord(
                          mode: MusicRenderMode.extreme,
                          elapsedMs: 9200,
                          rtf: 0.90,
                          testedAtMs: 1,
                        ),
                      },
                      onProbeRenderMode: (_, _) async {},
                    ),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('radio_probe_btn')), findsNothing);
        expect(find.byKey(const Key('radio_probe_rtf_readout')), findsNothing);
        expect(find.text('试测'), findsNothing);
        expect(find.text('应用并播放'), findsOneWidget);
      },
    );
  });

  group('Act III breathing loading feedback for buffering & late prebuffer', () {
    testWidgets(
      'isPromotedBuffering & waitingForLatePrebuffer show calm Act III breathing and stop at 0fps on play',
      (tester) async {
        final base = InfinityFmViewState(
          station: FmStation.byId('lofi_piano'),
          tune: const MusicTuneConfig(presetId: 'lofi_piano'),
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 4,
          stageTotal: 10,
          isPromotedBuffering: true,
          positionMs: 0,
        );

        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: MorandiPalette.slateMist,
                viewState: base,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.pump();

        final choreoFinder = find.byType(BraunRadioTuneChoreography);
        expect(choreoFinder, findsOneWidget);
        final choreo = tester.widget<BraunRadioTuneChoreography>(choreoFinder);
        expect(choreo.startInBreathing, isTrue);
        expect(choreo.onWriteSong, isNull);
        expect(choreo.onSkip, isNull);
        expect(find.byKey(const Key('music_crystal_progress_bar')), findsOneWidget);
        expect(find.byKey(const Key('music_stage_stepper')), findsOneWidget);

        final state = tester.state<BraunRadioTuneChoreographyState>(choreoFinder);
        expect(state.currentProgress, equals(1.0));
        expect(state.isTicking, isTrue);

        // Enforce strict >= 70ms throttle in breathing mode.
        final startCount = state.repaintCount;
        state.handleTickForTest(const Duration(milliseconds: 100));
        state.handleTickForTest(const Duration(milliseconds: 130));
        state.handleTickForTest(const Duration(milliseconds: 150));
        expect(state.repaintCount, equals(startCount + 1));
        state.handleTickForTest(const Duration(milliseconds: 175));
        expect(state.repaintCount, equals(startCount + 2));

        // Switch to waitingForLatePrebuffer in idle state -> stays in breathing mode.
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: MorandiPalette.slateMist,
                viewState: InfinityFmViewState(
                  station: FmStation.byId('lofi_piano'),
                  tune: const MusicTuneConfig(presetId: 'lofi_piano'),
                  state: MusicPlaybackState.idle,
                  waitingForLatePrebuffer: true,
                  prebufferStage: MusicGenStage.decodingAudio,
                ),
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.pump();
        expect(choreoFinder, findsOneWidget);
        expect(
          tester.widget<BraunRadioTuneChoreography>(choreoFinder).startInBreathing,
          isTrue,
        );

        // Once audio starts playing, choreography disappears (0fps).
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: MorandiPalette.slateMist,
                viewState: InfinityFmViewState(
                  station: FmStation.byId('lofi_piano'),
                  tune: const MusicTuneConfig(presetId: 'lofi_piano'),
                  state: MusicPlaybackState.playing,
                  positionMs: 1200,
                  durationMs: 28000,
                  seekableMs: 14000,
                ),
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.pump();
        expect(choreoFinder, findsNothing);
      },
    );

    testWidgets(
      'breathing mode respects disableAnimations (0fps)',
      (tester) async {
        await tester.pumpWidget(
          _app(
            disableAnimations: true,
            home: Scaffold(
              body: BraunRadioTuneChoreography(
                palette: MorandiPalette.slateMist,
                targetFrequencyMhz: 88.4,
                startInBreathing: true,
                active: true,
              ),
            ),
          ),
        );
        await tester.pump();
        final state = tester.state<BraunRadioTuneChoreographyState>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(state.isTicking, isFalse);
        expect(state.currentProgress, equals(1.0));
      },
    );
  });

  group('Fullscreen LyricEditorPage & 7-kind song structure', () {
    test('parseLyricsToBlocks & compileBlocksToLyrics support all 7 kinds and pre-chorus aliases', () {
      const source =
          '[intro]\n轻柔的前奏铺开\n\n'
          '[verse]\n末班车驶过长街\n\n'
          '[pre-chorus]\n风吹起衣角\n\n'
          '[chorus]\n把星光唱进耳机\n\n'
          '[bridge]\n如果雨还没停\n\n'
          '[instrumental]\n\n'
          '[outro]\n慢慢消散在夜色里';
      final blocks = parseLyricsToBlocks(source);
      expect(blocks.map((b) => b.kind).toList(), [
        LyricSectionKind.intro,
        LyricSectionKind.verse,
        LyricSectionKind.preChorus,
        LyricSectionKind.chorus,
        LyricSectionKind.bridge,
        LyricSectionKind.instrumental,
        LyricSectionKind.outro,
      ]);
      expect(compileBlocksToLyrics(blocks), equals(source));

      final aliasBlocks = parseLyricsToBlocks('[prechorus]\nA\n\n[pre_chorus]\nB');
      expect(aliasBlocks.map((b) => b.kind).toList(), [
        LyricSectionKind.preChorus,
        LyricSectionKind.preChorus,
      ]);
      expect(compileBlocksToLyrics(aliasBlocks), '[pre-chorus]\nA\n\n[pre-chorus]\nB');
    });

    testWidgets(
      'pushes PageRoute (not ModalBottomSheetRoute), switches structure via header, docks 开始唱 with keyboard, and passes 320dp @ 1.35x',
      (tester) async {
        tester.view.physicalSize = const Size(320 * 2, 640 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        Route<dynamic>? pushedRoute;
        final observer = _CaptureRouteObserver((r) => pushedRoute = r);

        await tester.pumpWidget(
          MaterialApp(
            locale: const Locale('zh', 'CN'),
            supportedLocales: AppStrings.supportedLocales,
            localizationsDelegates: AppStrings.localizationsDelegates,
            navigatorObservers: [observer],
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(context).copyWith(
                textScaler: const TextScaler.linear(1.35),
              ),
              child: child!,
            ),
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_lyric_page'),
                  onPressed: () => showLyricStationerySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    initialTitle: '',
                    initialRawLyrics: '',
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_lyric_page')));
        await tester.pumpAndSettle();

        expect(pushedRoute, isA<PageRoute<dynamic>>());
        expect(pushedRoute, isNot(isA<ModalBottomSheetRoute<dynamic>>()));
        expect(find.byKey(const Key('lyric_stationery_back_btn')), findsOneWidget);
        expect(find.byKey(const Key('lyric_duration_estimate')), findsOneWidget);

        // Explicit clickable header switches section type across all 6 vocal kinds.
        await tester.tap(find.byKey(const Key('stationery_header_0')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('stationery_pick_intro')), findsOneWidget);
        expect(find.byKey(const Key('stationery_pick_pre-chorus')), findsOneWidget);
        await tester.tap(find.byKey(const Key('stationery_pick_pre-chorus')));
        await tester.pumpAndSettle();
        expect(find.text('01 · 预副歌'), findsOneWidget);

        // All 7 unbordered add links exist in bottom toolbar.
        for (final key in const [
          Key('lyric_add_intro_btn'),
          Key('lyric_add_verse_btn'),
          Key('lyric_add_pre_chorus_btn'),
          Key('lyric_add_chorus_btn'),
          Key('lyric_add_bridge_btn'),
          Key('lyric_add_interlude_btn'),
          Key('lyric_add_outro_btn'),
        ]) {
          expect(find.byKey(key), findsOneWidget);
        }

        // Append interlude and remove it cleanly.
        await tester.ensureVisible(find.byKey(const Key('lyric_add_interlude_btn')));
        await tester.tap(find.byKey(const Key('lyric_add_interlude_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('stationery_interlude_2')), findsOneWidget);
        await tester.ensureVisible(find.byKey(const Key('stationery_remove_block_2')));
        await tester.tap(find.byKey(const Key('stationery_remove_block_2')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('stationery_interlude_2')), findsNothing);

        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'keyboard-open state keeps compact 开始唱 docked beside the structure toolbar',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            viewInsets: const EdgeInsets.only(bottom: 280),
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_lyric_kb'),
                  onPressed: () => showLyricStationerySheet(
                    context: ctx,
                    palette: MorandiPalette.celadonPorcelain,
                    initialTitle: '海边长堤',
                    initialRawLyrics: '[verse]\n潮水退去后的白色长堤',
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_lyric_kb')));
        await tester.pumpAndSettle();

        final singRect = tester.getRect(
          find.byKey(const Key('lyric_stationery_sing_btn')),
        );
        final chorusRect = tester.getRect(
          find.byKey(const Key('lyric_add_chorus_btn')),
        );
        // Inline in the same horizontal toolbar row above the keyboard.
        expect((singRect.center.dy - chorusRect.center.dy).abs(), lessThan(12));
        expect(singRect.left, greaterThan(chorusRect.right));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'zero-progress generating with waitingForLatePrebuffer goes directly to Act III breathing without write/skip CTAs',
      (tester) async {
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: MorandiPalette.slateMist,
                viewState: InfinityFmViewState(
                  station: FmStation.byId('lofi_piano'),
                  tune: const MusicTuneConfig(presetId: 'lofi_piano'),
                  state: MusicPlaybackState.generating,
                  waitingForLatePrebuffer: true,
                  isPromotedBuffering: false,
                  positionMs: 0,
                  stage: MusicGenStage.renderingFlow,
                  stageCurrent: 2,
                  stageTotal: 10,
                ),
                onOpenTune: () {},
                onFavorite: () {},
                onWriteSong: () {},
                onSkipTuningPrompt: () {},
              ),
            ),
          ),
        );
        await tester.pump();

        final choreo = tester.widget<BraunRadioTuneChoreography>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(choreo.startInBreathing, isTrue);
        expect(choreo.onWriteSong, isNull);
        expect(choreo.onSkip, isNull);
        expect(find.byKey(const Key('radio_tuning_write_song_btn')), findsNothing);
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(find.byKey(const Key('music_crystal_progress_bar')), findsOneWidget);
        expect(find.byKey(const Key('music_stage_stepper')), findsOneWidget);
      },
    );

    test(
      'MusicPromptCompiler treats intro and pre-chorus tags identically to verse and rejects empty [intro] as vocal',
      () {
        const body =
            '夜风吹过街角亮起的窗台我们听着雨声慢慢走过灯火阑珊处回望旧时光里的温暖笑容留住这一刻轻轻飘散在空气中的旋律直到黎明再次把城市唤醒慢慢亮起来';
        expect(body.length, equals(69));

        MusicTrackPlan compileWithTag(String tag) => MusicPromptCompiler.compile(
          stationId: 'lofi_piano',
          baseCaption: 'warm lofi piano',
          bpm: 96,
          seed: 7,
          mode: MusicPlaybackMode.lockedOneShot,
          lyrics: '[$tag]\n$body',
        );

        final versePlan = compileWithTag('verse');
        final introPlan = compileWithTag('intro');
        final preDashPlan = compileWithTag('pre-chorus');
        final preCompactPlan = compileWithTag('prechorus');
        final preSnakePlan = compileWithTag('pre_chorus');

        final verseTokens = MusicPromptCompiler.estimateLyricTokens('[verse]\n$body');
        for (final (tag, plan) in [
          ('intro', introPlan),
          ('pre-chorus', preDashPlan),
          ('prechorus', preCompactPlan),
          ('pre_chorus', preSnakePlan),
        ]) {
          expect(plan.isVocal, isTrue, reason: tag);
          expect(plan.durationSecs, equals(versePlan.durationSecs), reason: tag);
          expect(
            MusicPromptCompiler.estimateLyricTokens('[$tag]\n$body'),
            equals(verseTokens),
            reason: tag,
          );
          expect(plan.compiledLyrics, equals('[$tag]\n$body'), reason: tag);
        }

        final emptyIntroPlan = MusicPromptCompiler.compile(
          stationId: 'lofi_piano',
          baseCaption: 'warm lofi piano',
          bpm: 96,
          seed: 7,
          mode: MusicPlaybackMode.lockedOneShot,
          lyrics: '[intro]',
        );
        expect(emptyIntroPlan.isVocal, isFalse);
      },
    );

    testWidgets(
      'lyric editor top bar duration aligns flush right at 390dp and 320dp @ 1.35x and wraps over-capacity warning without truncation',
      (tester) async {
        for (final width in [390.0, 320.0]) {
          tester.view.physicalSize = Size(width * 2, 760 * 2);
          tester.view.devicePixelRatio = 2.0;
          addTearDown(tester.view.reset);

          const fullWarning = '约 1:56 · 描述与词量偏长，请精简几句以便完整演唱';
          await tester.pumpWidget(
            _app(
              textScale: 1.35,
              home: Builder(
                builder: (ctx) => Scaffold(
                  body: TextButton(
                    key: const Key('open_warn'),
                    onPressed: () => showLyricStationerySheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      initialTitle: '长词测试',
                      initialRawLyrics: '[verse]\n晚风掠过长街',
                      estimateDurationLabel: (_) => fullWarning,
                      isDurationOverCapacity: (_) => true,
                    ),
                    child: const Text('open'),
                  ),
                ),
              ),
            ),
          );

          await tester.tap(find.byKey(const Key('open_warn')));
          await tester.pumpAndSettle();

          final topDurRect = tester.getRect(
            find.byKey(const Key('lyric_duration_top_text')),
          );
          expect(
            width - topDurRect.right,
            inInclusiveRange(18, 24),
            reason: 'width=$width',
          );
          expect(
            find.byKey(const Key('lyric_capacity_warning_banner')),
            findsOneWidget,
          );
          final warnText = tester.widget<Text>(
            find.byKey(const Key('lyric_duration_estimate')),
          );
          expect(warnText.data, equals(fullWarning));
          expect(warnText.softWrap, isTrue);
          expect(warnText.overflow, isNot(TextOverflow.ellipsis));
          expect(tester.takeException(), isNull);

          await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
          await tester.pumpAndSettle();
        }
      },
    );

    testWidgets(
      'BPM wheel preserves consecutive drag steps within the same frame and reverses immediately at 60/160 bounds',
      (tester) async {
        final emitted = <int>[];
        var currentBpm = 84;
        await tester.pumpWidget(
          _app(
            home: StatefulBuilder(
              builder: (_, setState) => Scaffold(
                body: Center(
                  child: BraunBpmRuler(
                    key: const Key('bpm_unit'),
                    palette: MorandiPalette.slateMist,
                    bpm: currentBpm,
                    onChanged: (next) {
                      emitted.add(next);
                      setState(() => currentBpm = next);
                    },
                  ),
                ),
              ),
            ),
          ),
        );

        final center = tester.getCenter(find.byKey(const Key('bpm_unit')));
        final g = await tester.startGesture(center);
        // Cross kTouchSlop (18dp) to engage HorizontalDragGestureRecognizer, then
        // deliver two consecutive -10dp updates WITHOUT pumping in between.
        await g.moveBy(const Offset(-20, 0));
        emitted.clear();
        final baseAfterSlop = currentBpm;
        await g.moveBy(const Offset(-10, 0));
        await g.moveBy(const Offset(-10, 0));
        await g.up();
        await tester.pump();
        expect(emitted, equals([baseAfterSlop + 1, baseAfterSlop + 2]));

        // Hit upper bound 160 and immediately reverse +10dp -> 159.
        emitted.clear();
        currentBpm = 160;
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: Center(
                child: BraunBpmRuler(
                  key: const Key('bpm_unit'),
                  palette: MorandiPalette.slateMist,
                  bpm: currentBpm,
                  onChanged: emitted.add,
                ),
              ),
            ),
          ),
        );
        final gMax = await tester.startGesture(center);
        await gMax.moveBy(const Offset(-20, 0));
        await gMax.moveBy(const Offset(-10, 0));
        await gMax.moveBy(const Offset(10, 0));
        await gMax.up();
        expect(emitted, equals([159]));

        // Hit lower bound 60 and immediately reverse -10dp -> 61.
        emitted.clear();
        currentBpm = 60;
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: Center(
                child: BraunBpmRuler(
                  key: const Key('bpm_unit'),
                  palette: MorandiPalette.slateMist,
                  bpm: currentBpm,
                  onChanged: emitted.add,
                ),
              ),
            ),
          ),
        );
        final gMin = await tester.startGesture(center);
        await gMin.moveBy(const Offset(20, 0));
        await gMin.moveBy(const Offset(10, 0));
        await gMin.moveBy(const Offset(-10, 0));
        await gMin.up();
        expect(emitted, equals([61]));
      },
    );

    testWidgets(
      'BPM wheel Semantics step strictly by ±1 across boundaries 60, 84, 159, 160',
      (tester) async {
        final cases = <(int bpm, int? inc, int? dec)>[
          (60, 61, null),
          (84, 85, 83),
          (159, 160, 158),
          (160, null, 159),
        ];

        for (final (bpm, expInc, expDec) in cases) {
          final emitted = <int>[];
          final semHandle = tester.ensureSemantics();
          try {
            await tester.pumpWidget(
              _app(
                home: Scaffold(
                  body: Center(
                    child: BraunBpmRuler(
                      palette: MorandiPalette.slateMist,
                      bpm: bpm,
                      onChanged: emitted.add,
                    ),
                  ),
                ),
              ),
            );
            final sem = tester.widget<Semantics>(
              find.descendant(
                of: find.byType(BraunBpmRuler),
                matching: find.byWidgetPredicate(
                  (w) => w is Semantics && w.properties.slider == true,
                ),
              ),
            );
            expect(sem.properties.value, equals('$bpm BPM'));
            expect(
              sem.properties.increasedValue,
              equals(expInc == null ? null : '$expInc BPM'),
            );
            expect(
              sem.properties.decreasedValue,
              equals(expDec == null ? null : '$expDec BPM'),
            );
            expect(sem.properties.onIncrease != null, equals(expInc != null));
            expect(sem.properties.onDecrease != null, equals(expDec != null));
            sem.properties.onIncrease?.call();
            sem.properties.onDecrease?.call();
            expect(
              emitted,
              equals([?expInc, ?expDec]),
              reason: 'bpm=$bpm',
            );
          } finally {
            semHandle.dispose();
          }
        }
      },
    );

    testWidgets(
      'same fullscreen route preserves text/selection and single CTA across keyboard toggle, and focuses newly appended vocal block',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final insetNotifier = ValueNotifier<double>(0.0);
        addTearDown(insetNotifier.dispose);

        await tester.pumpWidget(
          ValueListenableBuilder<double>(
            valueListenable: insetNotifier,
            builder: (_, kb, _) => _app(
              viewInsets: EdgeInsets.only(bottom: kb),
              home: Builder(
                builder: (ctx) => Scaffold(
                  body: TextButton(
                    key: const Key('open_kb_toggle'),
                    onPressed: () => showLyricStationerySheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      initialTitle: '键盘测试',
                      initialRawLyrics: '',
                    ),
                    child: const Text('open'),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_kb_toggle')));
        await tester.pumpAndSettle();

        final field0 = find.byKey(const Key('stationery_block_field_0'));
        await tester.tap(field0);
        await tester.enterText(field0, '旧段第一句');
        final ctrl0 = tester.widget<TextField>(field0).controller!;
        ctrl0.selection = const TextSelection(baseOffset: 1, extentOffset: 3);
        await tester.pump();

        // Open keyboard on the exact same route.
        insetNotifier.value = 280.0;
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sing_btn')), findsOneWidget);
        expect(ctrl0.text, equals('旧段第一句'));
        expect(
          ctrl0.selection,
          equals(const TextSelection(baseOffset: 1, extentOffset: 3)),
        );

        // Close keyboard on the exact same route.
        insetNotifier.value = 0.0;
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sing_btn')), findsOneWidget);
        expect(ctrl0.text, equals('旧段第一句'));
        expect(
          ctrl0.selection,
          equals(const TextSelection(baseOffset: 1, extentOffset: 3)),
        );

        // Focus block 0, append a bridge section, and type via IME -> must land in new block 2!
        await tester.tap(field0);
        await tester.pump();
        await tester.tap(find.byKey(const Key('lyric_add_bridge_btn')));
        await tester.pumpAndSettle();
        tester.testTextInput.enterText('新桥段文字');
        await tester.pump();

        final ctrl2 = tester
            .widget<TextField>(find.byKey(const Key('stationery_block_field_2')))
            .controller!;
        expect(ctrl2.text, equals('新桥段文字'));
        expect(ctrl0.text, equals('旧段第一句'));
      },
    );

    testWidgets(
      'standalone empty [intro] round-trips losslessly with [verse] body and keeps 开始唱 disabled alone',
      (tester) async {
        // Pure unit round-trip.
        const rawWithIntro = '[intro]\n[verse]\n正文';
        final parsed = parseLyricsToBlocks(rawWithIntro);
        expect(parsed, equals([
          const LyricBlock(kind: LyricSectionKind.intro, text: ''),
          const LyricBlock(kind: LyricSectionKind.verse, text: '正文'),
        ]));
        final compiled = compileBlocksToLyrics(parsed);
        expect(compiled, equals('[intro]\n\n[verse]\n正文'));
        expect(parseLyricsToBlocks(compiled), equals(parsed));

        // Standalone empty [intro] only -> Start Singing stays disabled.
        LyricStationeryResult? saved;
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: Column(
                  children: [
                    TextButton(
                      key: const Key('open_empty_intro'),
                      onPressed: () => showLyricStationerySheet(
                        context: ctx,
                        palette: MorandiPalette.slateMist,
                        initialTitle: '纯前奏',
                        initialRawLyrics: '[intro]',
                      ),
                      child: const Text('empty'),
                    ),
                    TextButton(
                      key: const Key('open_intro_paste'),
                      onPressed: () async {
                        saved = await showLyricStationerySheet(
                          context: ctx,
                          palette: MorandiPalette.slateMist,
                          initialTitle: '前奏往返',
                          initialRawLyrics: '',
                        );
                      },
                      child: const Text('paste'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_empty_intro')));
        await tester.pumpAndSettle();
        final singBtn = tester.widget<Material>(
          find.byKey(const Key('lyric_stationery_sing_btn')),
        );
        expect(singBtn.color, isNot(equals(MorandiPalette.slateMist.ctaFill)));
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);

        // Close empty [intro] via discard.
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();

        // Paste `[intro]\n[verse]\n正文` -> save -> verify lossless compiled output.
        await tester.tap(find.byKey(const Key('open_intro_paste')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '[intro]\n[verse]\n正文',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(saved, isNotNull);
        expect(saved!.rawLyrics, contains('[intro]\n\n[verse]\n正文'));
      },
    );

    testWidgets(
      'auto-split on double Enter and tagged paste preserves focus in the new block without re-tapping',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_autosplit'),
                  onPressed: () => showLyricStationerySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    initialTitle: '自动分段焦点',
                    initialRawLyrics: '',
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_autosplit')));
        await tester.pumpAndSettle();

        // 1. Focus block 0 and enter double-newline -> focus moves automatically
        //    to newly created block 1 so typing continues with zero re-tap.
        final field0 = find.byKey(const Key('stationery_block_field_0'));
        await tester.tap(field0);
        await tester.pump();
        tester.testTextInput.enterText('第一段\n\n');
        await tester.pumpAndSettle();

        final field1 = find.byKey(const Key('stationery_block_field_1'));
        expect(
          tester.widget<TextField>(field1).focusNode?.hasFocus,
          isTrue,
        );
        tester.testTextInput.enterText('直接续写第二段');
        await tester.pump();
        expect(
          tester.widget<TextField>(field0).controller?.text,
          equals('第一段'),
        );
        expect(
          tester.widget<TextField>(field1).controller?.text,
          equals('直接续写第二段'),
        );

        // 2. Paste tagged multi-section lyrics into focused block 1 -> focus moves
        //    to the last vocal section and keeps typing at the end without re-tap.
        tester.testTextInput.enterText('[verse]\n上句\n\n[chorus]\n副歌开头');
        await tester.pumpAndSettle();

        final field2 = find.byKey(const Key('stationery_block_field_2'));
        final chorusCtrl = tester.widget<TextField>(field2).controller!;
        expect(
          tester.widget<TextField>(field2).focusNode?.hasFocus,
          isTrue,
        );
        expect(chorusCtrl.text, equals('副歌开头'));
        expect(chorusCtrl.selection.baseOffset, equals(chorusCtrl.text.length));

        tester.testTextInput.enterText('副歌开头续写');
        await tester.pump();
        expect(chorusCtrl.text, equals('副歌开头续写'));

        // 3. Pasting instrumental-only into focused block must not crash.
        tester.testTextInput.enterText('[instrumental]');
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'mid-block double Enter keeps cursor at start of second paragraph instead of jumping to end',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_mid_split'),
                  onPressed: () => showLyricStationerySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    initialTitle: '段中换行',
                    initialRawLyrics: '[verse]\n第一行第二行',
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_mid_split')));
        await tester.pumpAndSettle();

        final field0 = find.byKey(const Key('stationery_block_field_0'));
        await tester.tap(field0);
        await tester.pump();
        // Insert `\n\n` right between 第一行 and 第二行 -> cursor at offset 5 (start of 第二行).
        tester.testTextInput.updateEditingValue(
          const TextEditingValue(
            text: '第一行\n\n第二行',
            selection: TextSelection.collapsed(offset: 5),
          ),
        );
        await tester.pumpAndSettle();

        final field1 = find.byKey(const Key('stationery_block_field_1'));
        final ctrl1 = tester.widget<TextField>(field1).controller!;
        expect(tester.widget<TextField>(field1).focusNode?.hasFocus, isTrue);
        expect(ctrl1.text, equals('第二行'));
        expect(ctrl1.selection, equals(const TextSelection.collapsed(offset: 0)));

        // Type without re-tapping -> inserts at start of second block.
        tester.testTextInput.updateEditingValue(
          const TextEditingValue(
            text: '新句第二行',
            selection: TextSelection.collapsed(offset: 2),
          ),
        );
        await tester.pump();
        expect(
          tester.widget<TextField>(field0).controller?.text,
          equals('第一行'),
        );
        expect(ctrl1.text, equals('新句第二行'));
      },
    );

    testWidgets(
      'deleting sole remaining instrumental creates a fresh verse with a live FocusNode for auto-split continuation',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_sole_interlude'),
                  onPressed: () => showLyricStationerySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    initialTitle: '仅间奏',
                    initialRawLyrics: '[instrumental]',
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_sole_interlude')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('stationery_interlude_0')), findsOneWidget);

        // Delete the sole instrumental -> replaced by an empty verse with live FocusNode.
        await tester.tap(find.byKey(const Key('stationery_remove_block_0')));
        await tester.pumpAndSettle();

        final field0 = find.byKey(const Key('stationery_block_field_0'));
        expect(field0, findsOneWidget);
        expect(tester.widget<TextField>(field0).focusNode, isNotNull);

        await tester.tap(field0);
        await tester.pump();
        tester.testTextInput.enterText('新主歌\n\n');
        await tester.pumpAndSettle();

        final field1 = find.byKey(const Key('stationery_block_field_1'));
        expect(tester.widget<TextField>(field1).focusNode?.hasFocus, isTrue);
        tester.testTextInput.enterText('续写第二段');
        await tester.pump();
        expect(
          tester.widget<TextField>(field0).controller?.text,
          equals('新主歌'),
        );
        expect(
          tester.widget<TextField>(field1).controller?.text,
          equals('续写第二段'),
        );
        expect(tester.takeException(), isNull);
      },
    );
  });
}

class _CaptureRouteObserver extends NavigatorObserver {
  _CaptureRouteObserver(this.onPushed);
  final ValueChanged<Route<dynamic>> onPushed;

  @override
  void didPush(Route<dynamic> route, Route<dynamic>? previousRoute) {
    onPushed(route);
  }
}
