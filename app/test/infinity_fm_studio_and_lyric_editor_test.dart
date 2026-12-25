import 'dart:math' as math;

import 'package:bellbird/core/design/braun_primitives.dart';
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
import 'package:flutter/rendering.dart';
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
        final stationWheelRect = tester.getRect(
          find.byKey(const Key('radio_fm_ruler')),
        );
        final bpmAutoRect = tester.getRect(
          find.byKey(const Key('radio_tune_bpm_auto')),
        );
        final bpmWheelRect = tester.getRect(
          find.byKey(const Key('radio_bpm_ruler')),
        );

        // Must hug the right edge of its own column / sheet cleanly.
        expect(sheetRect.right - closeRect.right, inInclusiveRange(0, 26));
        expect(closeRect.left - scanRect.right, lessThanOrEqualTo(16));
        expect((stationWheelRect.right - addStationRect.right).abs(), lessThanOrEqualTo(1.5));
        expect(sheetRect.right - bpmAutoRect.right, inInclusiveRange(18, 22));
        expect((bpmWheelRect.left - stationWheelRect.right), closeTo(12.0, 1.0));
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

        // Select morning_folk (95.2 MHz, light aluminum) via station wheel.
        final wheelFinder = find.byKey(const Key('radio_fm_ruler'));
        tester.widget<BraunStationWheel>(wheelFinder).onSelectStation!(
          FmStation.byId('morning_folk'),
        );
        await tester.pumpAndSettle();

        expect(currentSheetColor(), equals(darkPal.sheetBackground));
        final folkSwatch = tester.widget<Container>(
          find.byKey(const Key('radio_station_preview_swatch')),
        );
        final folkDeco = folkSwatch.decoration! as BoxDecoration;
        expect(folkDeco.color, equals(folkPal.surfaceTop));
        expect(folkDeco.border, isNull);

        // Select focus_ambient (98.6 MHz, light celadon porcelain) via station wheel.
        tester.widget<BraunStationWheel>(wheelFinder).onSelectStation!(
          FmStation.byId('focus_ambient'),
        );
        await tester.pumpAndSettle();

        expect(currentSheetColor(), equals(darkPal.sheetBackground));
        final porcelainSwatch = tester.widget<Container>(
          find.byKey(const Key('radio_station_preview_swatch')),
        );
        final porcelainDeco = porcelainSwatch.decoration! as BoxDecoration;
        expect(porcelainDeco.color, equals(porcelainPal.surfaceTop));
        expect(porcelainDeco.border, isNull);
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

        expect(find.text('自动'), findsOneWidget);
        final bpmWheel = find.byKey(const Key('radio_bpm_ruler'));
        final wheelWidget = tester.widget<BraunBpmRuler>(bpmWheel);
        expect(wheelWidget.bpm, equals(84));

        // Drag up vertically (+BPM).
        await tester.drag(bpmWheel, const Offset(0, -180));
        await tester.pumpAndSettle();
        expect(find.text('恢复 ›'), findsOneWidget);
        final afterDrag = tester.widget<BraunBpmRuler>(bpmWheel).bpm;
        expect(afterDrag, greaterThan(84));

        // Tap bottom neighbor row (+1 BPM) and top neighbor row (-1 BPM).
        final rect = tester.getRect(bpmWheel);
        await tester.tapAt(Offset(rect.center.dx, rect.bottom - 18));
        await tester.pumpAndSettle();
        expect(tester.widget<BraunBpmRuler>(bpmWheel).bpm, equals(afterDrag + 1));

        await tester.tapAt(Offset(rect.center.dx, rect.top + 18));
        await tester.pumpAndSettle();
        expect(tester.widget<BraunBpmRuler>(bpmWheel).bpm, equals(afterDrag));

        // Reset back to auto.
        await tester.tap(find.byKey(const Key('radio_tune_bpm_auto')));
        await tester.pumpAndSettle();
        expect(find.text('自动'), findsOneWidget);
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
        expect(find.byKey(const Key('radio_tuning_write_song_btn')), findsNothing);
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
              ),
            ),
          ),
        );
        await tester.pump();

        final choreo = tester.widget<BraunRadioTuneChoreography>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(choreo.startInBreathing, isTrue);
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
      'vertical BPM wheel scrolls smoothly, clamps at 60/160 bounds, and syncs external resets without callback loops',
      (tester) async {
        final emitted = <int>[];
        var currentBpm = 84;
        await tester.pumpWidget(
          _app(
            home: StatefulBuilder(
              builder: (_, setState) => Scaffold(
                body: Center(
                  child: SizedBox(
                    width: 110,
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
          ),
        );

        final bpmFinder = find.byKey(const Key('bpm_unit'));
        // Drag up several items -> increases BPM strictly within bounds.
        await tester.drag(bpmFinder, const Offset(0, -160));
        await tester.pumpAndSettle();
        expect(emitted, isNotEmpty);
        expect(currentBpm, greaterThan(84));
        expect(currentBpm, lessThanOrEqualTo(BraunBpmRuler.maxBpm));

        // External jump to upper bound 160 must NOT emit a loop callback.
        emitted.clear();
        currentBpm = 160;
        await tester.pumpWidget(
          _app(
            home: StatefulBuilder(
              builder: (_, setState) => Scaffold(
                body: Center(
                  child: SizedBox(
                    width: 110,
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
          ),
        );
        expect(emitted, isEmpty);

        // Pulling further up past 160 clamps at 160; dragging down yields 159..
        await tester.drag(bpmFinder, const Offset(0, -120));
        await tester.pumpAndSettle();
        expect(currentBpm, equals(160));

        await tester.drag(bpmFinder, const Offset(0, 60));
        await tester.pumpAndSettle();
        expect(currentBpm, lessThan(160));

        // Lower bound 60 clamps cleanly without callback loop.
        emitted.clear();
        currentBpm = 60;
        await tester.pumpWidget(
          _app(
            home: StatefulBuilder(
              builder: (_, setState) => Scaffold(
                body: Center(
                  child: SizedBox(
                    width: 110,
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
          ),
        );
        expect(emitted, isEmpty);
        await tester.drag(bpmFinder, const Offset(0, 120));
        await tester.pumpAndSettle();
        expect(currentBpm, equals(60));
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

  group('Wave 8B borderless glass composer & dual vertical wheels', () {
    testWidgets(
      'dual wheels sit side-by-side (67/33 with 12dp gap), drop redundant ready label, and keep all controls borderless',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_8b'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: FmStation.byId('lofi_piano').palette,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    hooks: const RadioComposerHooks(
                      stationReadiness: {
                        'lofi_piano': FmStationReadiness.ready,
                        'rainy_jazz': FmStationReadiness.cold,
                      },
                    ),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_8b')));
        await tester.pumpAndSettle();

        final stationRect = tester.getRect(find.byKey(const Key('radio_fm_ruler')));
        final bpmRect = tester.getRect(find.byKey(const Key('radio_bpm_ruler')));
        expect(stationRect.height, equals(120.0));
        expect(bpmRect.height, equals(120.0));
        expect(stationRect.top, closeTo(bpmRect.top, 0.5));
        expect(bpmRect.left - stationRect.right, closeTo(12.0, 1.0));
        expect(stationRect.width / (stationRect.width + bpmRect.width), closeTo(0.67, 0.02));

        // Redundant "本地已就绪" status row must never appear visually.
        expect(find.textContaining('本地已就绪'), findsNothing);

        // Sheet dividers must be disabled and no BackdropFilter may be used.
        final scaffold = tester.widget<BraunSheetScaffold>(
          find.byKey(const Key('radio_tune_sheet')),
        );
        expect(scaffold.showDividers, isFalse);
        expect(find.byType(BackdropFilter), findsNothing);

        // Rolling segment toggle is retired; only borderless Quality bar remains.
        expect(find.byKey(const Key('radio_play_mode_toggle')), findsNothing);
        expect(find.byKey(const Key('radio_play_mode_rolling')), findsNothing);
        expect(find.text('音质'), findsOneWidget);
        final renderMode = tester.widget<BraunDetentBar<MusicRenderMode>>(
          find.byKey(const Key('radio_render_mode_toggle')),
        );
        expect(renderMode.borderless, isTrue);

        // No Container inside Composer may carry an outer BoxBorder.
        final sheetContainers = tester.widgetList<Container>(
          find.descendant(
            of: find.byKey(const Key('radio_tune_sheet')),
            matching: find.byType(Container),
          ),
        );
        for (final c in sheetContainers) {
          final deco = c.decoration;
          if (deco is BoxDecoration) {
            expect(deco.border, isNull);
          }
        }

        // Caption TextField uses InputBorder.none.
        final captionField = tester.widget<TextField>(
          find.byKey(const Key('radio_tune_caption_field')),
        );
        expect(captionField.decoration?.border, equals(InputBorder.none));
        expect(captionField.decoration?.enabledBorder, equals(InputBorder.none));
        expect(captionField.decoration?.focusedBorder, equals(InputBorder.none));
      },
    );

    testWidgets(
      'scrolling station wheel updates caption hintText live without mutating controller.text; reset clears override',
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
                  key: const Key('open_tune_caption'),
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

        await tester.tap(find.byKey(const Key('open_tune_caption')));
        await tester.pumpAndSettle();

        TextField captionField() => tester.widget<TextField>(
          find.byKey(const Key('radio_tune_caption_field')),
        );

        final lofi = FmStation.byId('lofi_piano');
        final jazz = FmStation.byId('rainy_jazz');
        expect(captionField().controller?.text, isEmpty);
        expect(captionField().decoration?.hintText, equals(lofi.caption));
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsNothing);

        // Real vertical drag to next station (rainy_jazz).
        await tester.drag(find.byKey(const Key('radio_fm_ruler')), const Offset(0, -60));
        await tester.pumpAndSettle();
        expect(captionField().controller?.text, isEmpty);
        expect(captionField().decoration?.hintText, equals(jazz.caption));
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsNothing);

        // Typing custom caption shows reset button; tapping it restores empty controller + live hint.
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          '自定义暖调氛围',
        );
        await tester.pump();
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsOneWidget);

        await tester.tap(find.byKey(const Key('radio_caption_reset_btn')));
        await tester.pump();
        expect(captionField().controller?.text, isEmpty);
        expect(captionField().decoration?.hintText, equals(jazz.caption));
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsNothing);

        // Applying keeps customCaption empty so pure station switches stay 0-NPU.
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(applied?.presetId, equals('rainy_jazz'));
        expect(applied?.customCaption, isEmpty);
      },
    );

    testWidgets(
      'tapping active centered station row opens station editor and dual footer keeps fixed write-song CTA with/without lyrics',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_edit'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: FmStation.byId('lofi_piano').palette,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_edit')));
        await tester.pumpAndSettle();

        expect(find.text('创作内容'), findsNothing);
        expect(find.text('声音描述'), findsOneWidget);
        expect(find.text('歌词'), findsNothing);
        expect(find.text('去写一首'), findsNothing);
        expect(find.text('写一首歌'), findsOneWidget);
        expect(find.text('应用并播放'), findsOneWidget);
        expect(find.byKey(const Key('radio_open_stationery_btn')), findsOneWidget);
        expect(find.byKey(const Key('radio_tune_write_lyric_btn')), findsOneWidget);
        expect(find.byKey(const Key('radio_tune_apply_btn')), findsOneWidget);

        // Tap active centered row to open station editor.
        await tester.tap(find.byKey(const Key('radio_band_directory_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('fm_station_editor_sheet')), findsOneWidget);

        // Dismiss editor and reopen composer with an active lyric title.
        Navigator.of(tester.element(find.byKey(const Key('fm_station_editor_sheet')))).pop();
        await tester.pumpAndSettle();
        Navigator.of(tester.element(find.byKey(const Key('radio_tune_sheet')))).pop();
        await tester.pumpAndSettle();

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_with_lyric'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.oatKhaki,
                    currentTune: const MusicTuneConfig(
                      presetId: 'morning_folk',
                      activeLyricId: 'sample_1',
                      customLyrics: '[verse]\n晚风吹过旧站台',
                    ),
                    hooks: const RadioComposerHooks(
                      lyricsNotebook: [
                        LyricDraft(
                          id: 'sample_1',
                          title: '末班车',
                          rawLyrics: '[verse]\n晚风吹过旧站台',
                          isBuiltIn: false,
                          updatedAtMs: 1,
                        ),
                      ],
                    ),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_tune_with_lyric')));
        await tester.pumpAndSettle();
        expect(find.text('创作内容'), findsNothing);
        expect(find.text('声音描述'), findsOneWidget);
        expect(find.text('歌词'), findsNothing);
        expect(find.text('《末班车》'), findsNothing);
        expect(find.text('末班车'), findsNothing);
        expect(find.text('去写一首'), findsNothing);
        expect(find.text('写一首歌'), findsOneWidget);
        expect(find.text('应用并播放'), findsOneWidget);
      },
    );

    testWidgets(
      'Wave 8F: pinned dual footer layout, actions, single-header reset, and WCAG AA contrast across all 8 palettes',
      (tester) async {
        double srgbToLinear(double c) =>
            c <= 0.03928 ? c / 12.92 : math.pow((c + 0.055) / 1.055, 2.4).toDouble();
        double luminance(Color c) =>
            0.2126 * srgbToLinear(c.r) +
            0.7152 * srgbToLinear(c.g) +
            0.0722 * srgbToLinear(c.b);
        double contrastRatio(Color fg, Color bg) {
          final l1 = luminance(fg);
          final l2 = luminance(bg);
          return (math.max(l1, l2) + 0.05) / (math.min(l1, l2) + 0.05);
        }

        for (final pal in MorandiPalette.allPalettes) {
          final leftContrast = contrastRatio(pal.ctaInk, pal.ctaFill);
          expect(
            leftContrast,
            greaterThanOrEqualTo(4.5),
            reason: 'Left solid CTA contrast failed for ${pal.key}: $leftContrast',
          );
          final glassOverlay = pal.isLight
              ? pal.ink.withValues(alpha: 0.08)
              : Colors.white.withValues(alpha: 0.11);
          final compositedGlass = Color.alphaBlend(glassOverlay, pal.sheetBackground);
          final rightContrast = contrastRatio(pal.ink, compositedGlass);
          expect(
            rightContrast,
            greaterThanOrEqualTo(4.5),
            reason: 'Right glass CTA contrast failed for ${pal.key}: $rightContrast',
          );
        }

        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        MusicTuneConfig? applied;
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_8f'),
                  onPressed: () async {
                    applied = await showRadioTuneSheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    );
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_8f')));
        await tester.pumpAndSettle();

        // Single header directly above glass caption field.
        final labelRect = tester.getRect(find.text('声音描述'));
        final fieldRect = tester.getRect(find.byKey(const Key('radio_tune_caption_field')));
        expect(find.text('创作内容'), findsNothing);
        expect(fieldRect.top, greaterThan(labelRect.bottom));
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsNothing);

        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          '自定义黑胶颗粒声',
        );
        await tester.pump();
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsOneWidget);
        expect(find.text('恢复默认'), findsOneWidget);

        // Equal-width 48dp pinned dual footer buttons separated by 10dp.
        final writeRect = tester.getRect(find.byKey(const Key('radio_tune_write_lyric_btn')));
        final applyRect = tester.getRect(find.byKey(const Key('radio_tune_apply_btn')));
        expect(writeRect.height, equals(48.0));
        expect(applyRect.height, equals(48.0));
        expect(writeRect.width, closeTo(applyRect.width, 0.5));
        expect(applyRect.left - writeRect.right, closeTo(10.0, 0.5));
        expect(writeRect.top, closeTo(applyRect.top, 0.5));

        final leftMat = tester.widget<Material>(find.byKey(const Key('radio_tune_write_lyric_btn')));
        final rightMat = tester.widget<Material>(find.byKey(const Key('radio_tune_apply_btn')));
        expect(leftMat.color, equals(MorandiPalette.slateMist.ctaFill));
        expect(rightMat.color, equals(Colors.white.withValues(alpha: 0.11)));

        // Tapping left button opens full-screen lyric editor.
        await tester.tap(find.byKey(const Key('radio_tune_write_lyric_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        if (find.byKey(const Key('lyric_close_discard_btn')).evaluate().isNotEmpty) {
          await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
          await tester.pumpAndSettle();
        }

        // Tapping right button applies and pops MusicTuneConfig.
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(applied?.presetId, equals('lofi_piano'));
        expect(applied?.customCaption, equals('自定义黑胶颗粒声'));
      },
    );

    testWidgets(
      '4 locales render borderless composer with zero overflow at 320dp @ 1.35x',
      (tester) async {
        tester.view.physicalSize = const Size(320 * 2, 740 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        for (final locale in const [
          Locale('zh', 'CN'),
          Locale('en', 'US'),
          Locale('es', 'ES'),
          Locale('th', 'TH'),
        ]) {
          await tester.pumpWidget(
            _app(
              locale: locale,
              textScale: 1.35,
              home: Builder(
                builder: (ctx) => Scaffold(
                  body: TextButton(
                    key: Key('open_320_${locale.languageCode}'),
                    onPressed: () => showRadioTuneSheet(
                      context: ctx,
                      palette: locale.languageCode == 'es'
                          ? MorandiPalette.oatKhaki
                          : MorandiPalette.slateMist,
                      currentTune: const MusicTuneConfig(
                        presetId: 'lofi_piano',
                        customCaption: 'Warm analog synth pad in light rain',
                        activeLyricId: 'l_long',
                        customLyrics: '[verse]\nA very long lyric line',
                      ),
                      hooks: RadioComposerHooks(
                        onImportPoster: () {},
                        lyricsNotebook: const [
                          LyricDraft(
                            id: 'l_long',
                            title: 'A Very Long Song Title For Narrow Screens',
                            rawLyrics: '[verse]\nA very long lyric line',
                            isBuiltIn: false,
                            updatedAtMs: 1,
                          ),
                        ],
                      ),
                    ),
                    child: const Text('open'),
                  ),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(Key('open_320_${locale.languageCode}')));
          await tester.pumpAndSettle();
          final s = AppStrings.of(
            tester.element(find.byKey(const Key('radio_tune_sheet'))),
          );
          final writeTextFinder = find.descendant(
            of: find.byKey(const Key('radio_tune_write_lyric_btn')),
            matching: find.text(s.radioWriteSongTitle),
          );
          final applyTextFinder = find.descendant(
            of: find.byKey(const Key('radio_tune_apply_btn')),
            matching: find.text(s.radioComposerGenerate),
          );
          expect(writeTextFinder, findsOneWidget);
          expect(applyTextFinder, findsOneWidget);
          final writePara = tester.renderObject<RenderParagraph>(
            find.descendant(of: writeTextFinder, matching: find.byType(RichText)),
          );
          final applyPara = tester.renderObject<RenderParagraph>(
            find.descendant(of: applyTextFinder, matching: find.byType(RichText)),
          );
          expect(
            writePara.didExceedMaxLines,
            isFalse,
            reason: 'Left button text truncated in locale ${locale.languageCode}',
          );
          expect(
            applyPara.didExceedMaxLines,
            isFalse,
            reason: 'Right button text truncated in locale ${locale.languageCode}',
          );
          expect(
            tester.takeException(),
            isNull,
            reason: 'Overflow in locale ${locale.languageCode}',
          );
          Navigator.of(tester.element(find.byKey(const Key('radio_tune_sheet')))).pop();
          await tester.pumpAndSettle();
        }
      },
    );

    testWidgets(
      'R1: both drum wheels deliver same-frame round-trip callbacks without dropping the return step',
      (tester) async {
        final stationCalls = <String>[];
        final stations = [
          FmStation.byId('lofi_piano'),
          FmStation.byId('rainy_jazz'),
          FmStation.byId('morning_folk'),
        ];
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: SizedBox(
                width: 240,
                child: BraunStationWheel(
                  palette: MorandiPalette.slateMist,
                  stations: stations,
                  activeStationId: 'lofi_piano',
                  onSelectStation: (st) => stationCalls.add(st.id),
                ),
              ),
            ),
          ),
        );
        final stationWheel = tester.widget<ListWheelScrollView>(
          find.descendant(
            of: find.byType(BraunStationWheel),
            matching: find.byType(ListWheelScrollView),
          ),
        );
        stationWheel.onSelectedItemChanged!(1);
        stationWheel.onSelectedItemChanged!(0);
        expect(stationCalls, equals(['rainy_jazz', 'lofi_piano']));

        final bpmCalls = <int>[];
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: SizedBox(
                width: 110,
                child: BraunBpmRuler(
                  palette: MorandiPalette.slateMist,
                  bpm: 84,
                  onChanged: bpmCalls.add,
                ),
              ),
            ),
          ),
        );
        final bpmWheel = tester.widget<ListWheelScrollView>(
          find.descendant(
            of: find.byType(BraunBpmRuler),
            matching: find.byType(ListWheelScrollView),
          ),
        );
        // Index 24 == 84 BPM, index 25 == 85 BPM.
        bpmWheel.onSelectedItemChanged!(25);
        bpmWheel.onSelectedItemChanged!(24);
        expect(bpmCalls, equals([85, 84]));
      },
    );

    testWidgets(
      'R1: appending a station at the end syncs post-frame so first pull-back fires onSelectStation',
      (tester) async {
        final base = [
          FmStation.byId('lofi_piano'),
          FmStation.byId('rainy_jazz'),
        ];
        final customEnd = const FmStation(
          id: 'custom_end',
          frequencyMhz: 107.8,
          customName: '深夜尾台',
          caption: 'warm tape echo',
          bpm: 90,
          keyscale: 'C major',
          timesignature: '4',
          paletteIndex: 2,
          isBuiltIn: false,
        );
        var stations = base;
        var activeId = 'lofi_piano';
        final emitted = <String>[];
        late StateSetter outerSetState;

        await tester.pumpWidget(
          _app(
            home: StatefulBuilder(
              builder: (_, setState) {
                outerSetState = setState;
                return Scaffold(
                  body: Center(
                    child: SizedBox(
                      width: 240,
                      child: BraunStationWheel(
                        palette: MorandiPalette.slateMist,
                        stations: stations,
                        activeStationId: activeId,
                        onSelectStation: (st) {
                          emitted.add(st.id);
                          setState(() => activeId = st.id);
                        },
                      ),
                    ),
                  ),
                );
              },
            ),
          ),
        );

        outerSetState(() {
          stations = [...base, customEnd];
          activeId = customEnd.id;
        });
        await tester.pumpAndSettle();

        final listWheel = tester.widget<ListWheelScrollView>(
          find.descendant(
            of: find.byType(BraunStationWheel),
            matching: find.byType(ListWheelScrollView),
          ),
        );
        final ctrl = listWheel.controller! as FixedExtentScrollController;
        expect(ctrl.selectedItem, equals(2));

        // First pull-back from newly appended end station must report rainy_jazz.
        await tester.drag(find.byType(BraunStationWheel), const Offset(0, 60));
        await tester.pumpAndSettle();
        expect(emitted, equals(['rainy_jazz']));
        expect(activeId, equals('rainy_jazz'));
      },
    );

    testWidgets(
      'R1: all 8 MorandiPalettes meet WCAG AA >= 4.5:1 for adjacent wheel rows',
      (tester) async {
        double contrastRatio(Color fg, Color bg) {
          final l1 = fg.computeLuminance();
          final l2 = bg.computeLuminance();
          final hi = l1 > l2 ? l1 : l2;
          final lo = l1 > l2 ? l2 : l1;
          return (hi + 0.05) / (lo + 0.05);
        }

        for (final pal in MorandiPalette.allPalettes) {
          await tester.pumpWidget(
            _app(
              home: Scaffold(
                body: Row(
                  children: [
                    SizedBox(
                      width: 220,
                      child: BraunStationWheel(
                        palette: pal,
                        stations: FmStation.defaultStations,
                        activeStationId: 'lofi_piano',
                        onSelectStation: (_) {},
                      ),
                    ),
                    SizedBox(
                      width: 110,
                      child: BraunBpmRuler(
                        palette: pal,
                        bpm: 84,
                        onChanged: (_) {},
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );

          final wheels = tester.widgetList<ListWheelScrollView>(
            find.byType(ListWheelScrollView),
          );
          expect(wheels.length, equals(2));
          for (final w in wheels) {
            final expectedAlpha = pal.isLight ? 0.72 : 0.62;
            expect(w.overAndUnderCenterOpacity, equals(expectedAlpha));
            final overSheet = Color.alphaBlend(
              pal.ink.withValues(alpha: expectedAlpha),
              pal.sheetBackground,
            );
            expect(
              contrastRatio(overSheet, pal.sheetBackground),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} sheet contrast',
            );
            final glassBg = Color.alphaBlend(
              Colors.white.withValues(alpha: pal.isLight ? 0.72 : 0.095),
              pal.sheetBackground,
            );
            final overGlass = Color.alphaBlend(
              pal.ink.withValues(alpha: expectedAlpha),
              glassBg,
            );
            expect(
              contrastRatio(overGlass, glassBg),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} glass contrast',
            );
          }
        }
      },
    );

    testWidgets(
      'R1: BraunStationWheel Semantics omits English readiness enums and steps cleanly',
      (tester) async {
        final stations = [
          FmStation.byId('lofi_piano'),
          FmStation.byId('rainy_jazz'),
          FmStation.byId('morning_folk'),
        ];
        final readiness = {
          'lofi_piano': FmStationReadiness.ready,
          'rainy_jazz': FmStationReadiness.loading,
          'morning_folk': FmStationReadiness.cold,
        };
        final semHandle = tester.ensureSemantics();
        try {
          var activeId = 'rainy_jazz';
          final emitted = <String>[];
          await tester.pumpWidget(
            _app(
              home: Scaffold(
                body: SizedBox(
                  width: 240,
                  child: BraunStationWheel(
                    palette: MorandiPalette.slateMist,
                    stations: stations,
                    activeStationId: activeId,
                    stationReadiness: readiness,
                    onSelectStation: (st) {
                      emitted.add(st.id);
                      activeId = st.id;
                    },
                  ),
                ),
              ),
            ),
          );
          final sem = tester.widget<Semantics>(
            find.descendant(
              of: find.byType(BraunStationWheel),
              matching: find.byWidgetPredicate(
                (w) => w is Semantics && w.properties.slider == true,
              ),
            ),
          );
          for (final text in [
            sem.properties.value,
            sem.properties.increasedValue,
            sem.properties.decreasedValue,
          ]) {
            expect(text, isNotNull);
            expect(text, isNot(contains('ready')));
            expect(text, isNot(contains('cold')));
            expect(text, isNot(contains('loading')));
          }
          sem.properties.onIncrease?.call();
          sem.properties.onDecrease?.call();
          expect(emitted, equals(['morning_folk', 'lofi_piano']));
        } finally {
          semHandle.dispose();
        }
      },
    );

    testWidgets(
      'R1: deleting active custom station clears residual caption and BPM for fallback station',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 2, 844 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final custom = const FmStation(
          id: 'custom_del',
          frequencyMhz: 106.0,
          customName: '临时自建台',
          caption: 'custom station texture',
          bpm: 110,
          keyscale: 'D major',
          timesignature: '4',
          paletteIndex: 1,
          isBuiltIn: false,
        );
        final stations = [FmStation.byId('lofi_piano'), custom];
        MusicTuneConfig? applied;

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_del'),
                  onPressed: () async {
                    applied = await showRadioTuneSheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      currentTune: const MusicTuneConfig(
                        presetId: 'custom_del',
                        customCaption: '临时覆盖描述',
                        bpm: 128,
                      ),
                      hooks: RadioComposerHooks(
                        stations: stations,
                        onDeleteCustomStation: (_) async => true,
                      ),
                    );
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_del')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsOneWidget);
        expect(find.text('恢复 ›'), findsOneWidget);

        // Open station editor for active custom station and delete it.
        await tester.tap(find.byKey(const Key('radio_band_directory_btn')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('删除电台'));
        await tester.tap(find.text('删除电台'));
        await tester.pumpAndSettle();

        // Fallback station must have empty caption controller, hidden reset, and auto BPM.
        final captionField = tester.widget<TextField>(
          find.byKey(const Key('radio_tune_caption_field')),
        );
        expect(captionField.controller?.text, isEmpty);
        expect(
          captionField.decoration?.hintText,
          equals(FmStation.byId('lofi_piano').caption),
        );
        expect(find.byKey(const Key('radio_caption_reset_btn')), findsNothing);
        expect(find.text('自动'), findsOneWidget);

        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(applied?.presetId, equals('lofi_piano'));
        expect(applied?.customCaption, isEmpty);
        expect(applied?.bpm, isNull);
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
