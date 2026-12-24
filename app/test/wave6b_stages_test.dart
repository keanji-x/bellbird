import 'package:bellbird/core/capabilities/model_capabilities.dart';
import 'package:bellbird/core/design/braun_crystal_progress_bar.dart';
import 'package:bellbird/core/design/braun_linear_scale.dart';
import 'package:bellbird/core/design/braun_primitives.dart';
import 'package:bellbird/core/design/braun_script_stage.dart';
import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/engine_bridge_api.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/braun_dot_matrix_wave.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/tts_reading/player_controls.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:bellbird/shell/terminal_boot_workspace.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter/rendering.dart' show RenderParagraph;
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

Widget _wrap(Widget child, {Locale locale = const Locale('zh', 'CN')}) {
  return MaterialApp(
    locale: locale,
    localizationsDelegates: AppStrings.localizationsDelegates,
    supportedLocales: AppStrings.supportedLocales,
    home: Scaffold(
      backgroundColor: MorandiPalette.slateMist.surfaceBottom,
      body: child,
    ),
  );
}

bool _hasPlayerSymbol(Widget w, PlayerSymbol sym) {
  if (w is PlayerIcon) return w.symbol == sym;
  return false;
}

void main() {
  group('Wave 6B — Boot & Header', () {
    testWidgets('TerminalBootWorkspace renders centered BraunLinearScale with model short name and un-underlined link', (tester) async {
      final ws = TerminalBootWorkspace(
        knownModality: ModelModality.music,
        palette: MorandiPalette.slateMist,
        fromPalette: MorandiPalette.slateMist,
        paletteEpoch: 'boot_1',
        initProgress: const EngineInitProgress(
          stage: EngineInitStage.loadingEngine,
          modelName: 'ACE-Step Flash',
          modality: ModelModality.music,
        ),
        showLoadingHint: true,
        onSwitchModel: () {},
        modelShortName: 'ACE-Step Flash',
      );
      await tester.pumpWidget(
        _wrap(
          Builder(
            builder: (ctx) => Column(
              children: [
                Expanded(child: ws.buildCanvas(ctx, MorandiPalette.slateMist)),
                ws.buildFooter(ctx, MorandiPalette.slateMist, false, 800),
              ],
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
      expect(find.byKey(const Key('boot_model_short_name')), findsOneWidget);
      expect(find.text('ACE-Step Flash'), findsOneWidget);
      expect(find.byKey(const Key('boot_calibration_readout')), findsOneWidget);
      expect(find.byType(BraunLinearScale), findsOneWidget);
      final linkText = tester.widget<Text>(find.text('切换其他模型'));
      expect(linkText.style?.decoration, TextDecoration.none);
      expect(
        find.descendant(
          of: find.byKey(const Key('boot_switch_model_btn')),
          matching: find.byType(DecoratedBox),
        ),
        findsNothing,
      );
    });

    testWidgets('Music VoiceHeader renders 2-line clean title, eyebrow suffix, [heart, share, settings], and zero grille', (tester) async {
      var favTapped = 0;
      var shareTapped = 0;
      var settingsTapped = 0;
      await tester.pumpWidget(
        _wrap(
          VoiceHeader(
            palette: MorandiPalette.slateMist,
            voice: const VoiceItem(
              voiceId: 'base_speaker',
              rawDisplayName: 'Base',
              title: '温润男声',
              genre: 'Narration',
              languageTag: 'zh-CN',
              previewText: '你好',
              palette: MorandiPalette.slateMist,
            ),
            titleOverride: '深夜钢琴',
            modelLabel: 'ACE-Step',
            eyebrowSuffix: 'FM 88.4',
            isMusic: true,
            htpActive: true,
            compact: false,
            playing: true,
            amplitude: 0.4,
            onSelect: () {},
            onFavorite: () => favTapped++,
            onShare: () => shareTapped++,
            onSettings: () => settingsTapped++,
          ),
        ),
      );

      expect(find.byType(VoiceHeader), findsOneWidget);
      expect(find.text('ACE-Step'), findsOneWidget);
      expect(find.textContaining('FM 88.4'), findsOneWidget);
      expect(find.text('深夜钢琴'), findsOneWidget);
      expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
      for (final key in [
        const Key('music_favorite_btn'),
        const Key('header_share_poster_btn'),
        const Key('system_settings_btn'),
      ]) {
        final sz = tester.getSize(find.byKey(key));
        expect(sz.width, greaterThanOrEqualTo(44));
        expect(sz.height, greaterThanOrEqualTo(44));
      }
      await tester.tap(find.byKey(const Key('music_favorite_btn')));
      await tester.tap(find.byKey(const Key('header_share_poster_btn')));
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      expect(favTapped, 1);
      expect(shareTapped, 1);
      expect(settingsTapped, 1);
    });

    testWidgets('VoiceHeader at 320dp keeps FM frequency and English long channel name untruncated', (tester) async {
      tester.view.physicalSize = const Size(640, 1280);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(tester.view.reset);

      await tester.pumpWidget(
        _wrap(
          VoiceHeader(
            palette: MorandiPalette.slateMist,
            voice: const VoiceItem(
              voiceId: 'base_speaker',
              rawDisplayName: 'Base',
              title: 'Natural',
              genre: 'Narration',
              languageTag: 'en-US',
              previewText: 'Hello',
              palette: MorandiPalette.slateMist,
            ),
            titleOverride: 'Late-Night Piano',
            modelLabel: 'ACE-Step Flash Music 2.0B',
            eyebrowSuffix: 'FM 88.4',
            isMusic: true,
            htpActive: true,
            compact: false,
            playing: true,
            amplitude: 0.4,
            onSelect: () {},
            onSwitchModel: () {},
            onFavorite: () {},
            onShare: () {},
            onSettings: () {},
          ),
          locale: const Locale('en', 'US'),
        ),
      );
      await tester.pumpAndSettle();

      final suffixFinder = find.byKey(const Key('header_eyebrow_suffix'));
      expect(suffixFinder, findsOneWidget);
      final suffixParagraph = tester.renderObject<RenderParagraph>(suffixFinder);
      expect(suffixParagraph.didExceedMaxLines, isFalse);
      expect(suffixParagraph.text.toPlainText(), contains('FM 88.4'));

      final titleFinder = find.text('Late-Night Piano');
      expect(titleFinder, findsOneWidget);
      final titleParagraph = tester.renderObject<RenderParagraph>(titleFinder);
      expect(titleParagraph.didExceedMaxLines, isFalse);
      expect(tester.takeException(), isNull);
    });
  });

  group('Wave 6B — Settings Migration & Poster Import', () {
    testWidgets('showReadingSettings uses BraunSheetScaffold and returns importPoster action only when enabled', (tester) async {
      ReadingSettingsAction? result;
      await tester.pumpWidget(
        _wrap(
          Builder(
            builder: (ctx) => TextButton(
              key: const Key('open_music_settings'),
              onPressed: () async {
                result = await showReadingSettings(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  setup: const ReadingSetup(
                    enabled: false,
                    opened: false,
                    autoStart: false,
                  ),
                  openBattery: () async => true,
                  openAutoStart: () async => true,
                  systemTtsEligible: false,
                  showImportPoster: true,
                );
              },
              child: const Text('Open'),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_music_settings')));
      await tester.pumpAndSettle();

      expect(find.byType(BraunSheetScaffold), findsOneWidget);
      expect(find.byType(BraunSectionLabel), findsWidgets);
      expect(find.byType(BraunEtchedRow), findsWidgets);
      final importRow = find.byKey(const Key('settings_import_poster_row'));
      expect(importRow, findsOneWidget);
      expect(
        find.descendant(
          of: importRow,
          matching: find.byWidgetPredicate(
            (w) => _hasPlayerSymbol(w, PlayerSymbol.importPoster),
          ),
        ),
        findsOneWidget,
      );
      expect(find.text('导入收音机海报'), findsOneWidget);
      expect(find.text('从系统相册识图还原'), findsOneWidget);

      await tester.tap(importRow);
      await tester.pumpAndSettle();
      expect(result, ReadingSettingsAction.importPoster);

      // Hidden when showImportPoster == false (TTS mode).
      await tester.pumpWidget(
        _wrap(
          Builder(
            builder: (ctx) => TextButton(
              key: const Key('open_tts_settings'),
              onPressed: () => showReadingSettings(
                context: ctx,
                palette: MorandiPalette.slateMist,
                setup: const ReadingSetup(
                  enabled: true,
                  opened: true,
                  autoStart: false,
                ),
                openBattery: () async => true,
                openAutoStart: () async => true,
                systemTtsEligible: true,
                showImportPoster: false,
              ),
              child: const Text('Open TTS'),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_tts_settings')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings_import_poster_row')), findsNothing);
      // Right-column semantic rule: enabled status row uses accent; nav rows use iconMuted.
      final activeRow = tester.widget<BraunEtchedRow>(
        find.byWidgetPredicate(
          (w) => w is BraunEtchedRow && w.title == AppStrings.zh.systemTtsEngineTitle,
        ),
      );
      final modelsRow = tester.widget<BraunEtchedRow>(
        find.byKey(const Key('settings_models_row')),
      );
      expect(activeRow.isActiveState, isTrue);
      expect(modelsRow.isActiveState, isFalse);
    });
  });

  group('Wave 6B — Unified BraunScriptStage, Crystal Bar, Monotonic Triad & Bare Link', () {
    testWidgets('TTS ReadingWindow uses BraunScriptStage and PlayerControls drops capsule border', (tester) async {
      int? jumped;
      await tester.pumpWidget(
        _wrap(
          Column(
            children: [
              Expanded(
                child: ReadingWindow(
                  lines: const ['第一句引子', '当前正在朗读的主角句', '下一句预告'],
                  activeLine: 1,
                  ink: MorandiPalette.slateMist.ink,
                  palette: MorandiPalette.slateMist,
                  metaTitle: '秋风旧信',
                  onSelect: (i) => jumped = i,
                ),
              ),
              PlayerControls(
                palette: MorandiPalette.slateMist,
                compact: false,
                phase: PreviewPhase.ready,
                showWaitHint: false,
                capabilities: const ModelCapabilities(),
                roleMode: false,
                engineStatus: const EngineStatus(ready: true, htpActive: true),
                prompt: ReadingPrompt.enable,
                onEdit: () {},
                onEnable: () {},
                onSkip: (_) {},
                onPlay: () {},
                onVoices: () {},
              ),
            ],
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(BraunScriptStage), findsOneWidget);
      expect(find.text('秋风旧信 · 2 / 3'), findsOneWidget);
      final hero = tester.widget<Text>(find.text('当前正在朗读的主角句'));
      expect(hero.style?.fontSize, 26);
      expect(hero.style?.fontWeight, FontWeight.w700);
      await tester.tap(find.text('下一句预告'));
      expect(jumped, 2);

      // Setup prompt link has zero StadiumBorder capsule wrapper.
      final setupBar = find.byKey(const Key('open_tts_settings_btn'));
      expect(setupBar, findsOneWidget);
      expect(
        find.descendant(
          of: setupBar,
          matching: find.byWidgetPredicate(
            (w) =>
                w is DecoratedBox &&
                w.decoration is ShapeDecoration &&
                (w.decoration as ShapeDecoration).shape is StadiumBorder,
          ),
        ),
        findsNothing,
      );
    });

    testWidgets('InfinityFmCanvas swaps dot-matrix wave for BraunScriptStage when lyrics exist and supports crystal seek + monotonic triad', (tester) async {
      final seeked = <int>[];
      const lyricText = '[verse]\n晚风吹过海岸\n\n[chorus]\n这一刻刚好留在心间\n不必追问终点在哪边';

      // 1. Lyrics mode: BraunScriptStage visible, BraunDotMatrixWave completely absent.
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: lyricText),
              state: MusicPlaybackState.playing,
              positionMs: 8000,
              durationMs: 28000,
              seekableMs: 28000,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSeekMs: seeked.add,
          ),
        ),
      );
      await tester.pump();

      expect(find.byType(BraunScriptStage), findsOneWidget);
      expect(find.byType(BraunDotMatrixWave), findsNothing);
      expect(find.text('这一刻刚好留在心间'), findsOneWidget);
      expect(find.textContaining('深夜钢琴'), findsOneWidget);
      expect(find.byKey(const Key('music_main_fm_dial')), findsNothing);
      expect(find.byType(BraunCrystalProgressBar), findsOneWidget);

      // Drag crystal progress bar to seek.
      final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
      await tester.tapAt(Offset(barRect.left + barRect.width * 0.5, barRect.bottom - 18));
      await tester.pump();
      expect(seeked, isNotEmpty);
      expect(seeked.last, greaterThan(10000));

      // 2. Instrumental mode: BraunDotMatrixWave visible, BraunScriptStage absent.
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              segmentId: 'seg_1',
              stage: MusicGenStage.renderingFlow,
              stageCurrent: 70,
              stageTotal: 100,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      await tester.pump();

      expect(find.byType(BraunDotMatrixWave), findsOneWidget);
      expect(find.byType(BraunScriptStage), findsNothing);
      final triadBefore = tester.widget<BraunSignalTriad>(
        find.byKey(const Key('music_stage_stepper')),
      );
      expect(triadBefore.states, const [
        TriadLedState.done,
        TriadLedState.active,
        TriadLedState.idle,
      ]);

      // Noisy backward callback within SAME segmentId must NOT regress triad LEDs.
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              segmentId: 'seg_1',
              stage: MusicGenStage.composingLm,
              stageCurrent: 10,
              stageTotal: 100,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      await tester.pump();

      final triadLatched = tester.widget<BraunSignalTriad>(
        find.byKey(const Key('music_stage_stepper')),
      );
      expect(triadLatched.states, const [
        TriadLedState.done,
        TriadLedState.active,
        TriadLedState.idle,
      ]);

      // Consecutive generating -> generating with NEW segmentId immediately resets latch!
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              segmentId: 'seg_2',
              stage: MusicGenStage.composingLm,
              stageCurrent: 10,
              stageTotal: 100,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      await tester.pump();

      final triadReset = tester.widget<BraunSignalTriad>(
        find.byKey(const Key('music_stage_stepper')),
      );
      expect(triadReset.states, const [
        TriadLedState.active,
        TriadLedState.idle,
        TriadLedState.idle,
      ]);
    });

    testWidgets('ReadingWindow anchors active hero line in viewport for 15-line long script (initial and jump)', (tester) async {
      final longLines = List<String>.generate(
        15,
        (i) => '长文测试第 ${i + 1} 句内容用于校验零动画滚动定位',
      );
      await tester.pumpWidget(
        _wrap(
          SizedBox(
            height: 360,
            child: ReadingWindow(
              lines: longLines,
              activeLine: 11,
              ink: MorandiPalette.slateMist.ink,
              palette: MorandiPalette.slateMist,
              onSelect: (_) {},
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump();

      final viewport = tester.getRect(find.byType(ReadingWindow));
      final hero12 = tester.getRect(find.text(longLines[11]));
      expect(hero12.top, greaterThanOrEqualTo(viewport.top));
      expect(hero12.bottom, lessThanOrEqualTo(viewport.bottom));

      // Jump from line 12 to line 14 and ensure line 14 stays inside viewport.
      await tester.pumpWidget(
        _wrap(
          SizedBox(
            height: 360,
            child: ReadingWindow(
              lines: longLines,
              activeLine: 13,
              ink: MorandiPalette.slateMist.ink,
              palette: MorandiPalette.slateMist,
              onSelect: (_) {},
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump();
      final hero14 = tester.getRect(find.text(longLines[13]));
      expect(hero14.top, greaterThanOrEqualTo(viewport.top));
      expect(hero14.bottom, lessThanOrEqualTo(viewport.bottom));
    });

    testWidgets('BraunCrystalProgressBar cancel clears scrub preview and resume candidate respects resumeLyrics', (tester) async {
      // 1. Cancel drag restores actual timecode instead of leaving stale scrub preview.
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.playing,
              segmentId: 'seg_cancel',
              positionMs: 5000,
              durationMs: 30000,
              seekableMs: 30000,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSeekMs: (_) {},
          ),
        ),
      );
      await tester.pump();
      expect(find.text('00:05'), findsOneWidget);

      final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
      final drag = await tester.startGesture(
        Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
      );
      await drag.moveBy(Offset(barRect.width * 0.5, 0));
      await tester.pump();
      expect(find.text('00:05'), findsNothing);

      await drag.cancel();
      await tester.pump();
      expect(find.text('00:05'), findsOneWidget);

      // 2. Resume candidate with lyrics renders BraunScriptStage (no dot-matrix wave).
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.idle,
              resumeCandidate: const MusicCachedTrack(
                id: 'cached_vocal',
                title: '末班车',
                presetId: 'lofi_piano',
                seed: 42,
                caption: 'vocal ballad',
                durationMs: 28000,
                sizeBytes: 1024,
                createdAtMs: 1000,
                lyricId: 'lyric_1',
                isVocal: true,
              ),
              resumeLyrics: '[chorus]\n晚风停在旧街角',
              durationMs: 28000,
              seekableMs: 28000,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      await tester.pump();
      expect(find.byType(BraunScriptStage), findsOneWidget);
      expect(find.byType(BraunDotMatrixWave), findsNothing);
      expect(find.text('晚风停在旧街角'), findsOneWidget);
    });

    testWidgets('dragging track A across seamless transition A -> B never seeks track B', (tester) async {
      final seeked = <int>[];
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.playing,
              segmentId: 'seg_a',
              positionMs: 4000,
              durationMs: 30000,
              seekableMs: 30000,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSeekMs: seeked.add,
          ),
        ),
      );
      await tester.pump();

      final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
      final drag = await tester.startGesture(
        Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
      );
      await drag.moveBy(Offset(barRect.width * 0.4, 0));
      await tester.pump();

      // Seamless handoff to track B while finger is still down.
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.playing,
              segmentId: 'seg_b',
              positionMs: 1000,
              durationMs: 30000,
              seekableMs: 30000,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSeekMs: seeked.add,
          ),
        ),
      );
      await tester.pump();
      await drag.up();
      await tester.pump();

      expect(seeked, isEmpty);
      expect(find.text('00:01'), findsOneWidget);

      // Fresh gesture on track B immediately succeeds.
      final freshDrag = await tester.startGesture(
        Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
      );
      await freshDrag.moveBy(Offset(barRect.width * 0.5, 0));
      await freshDrag.up();
      await tester.pump();
      expect(seeked, hasLength(1));
      expect(seeked.single, greaterThan(15000));
    });

    testWidgets('seekSessionKey blocks tap, pre-threshold drag, and dot-matrix drag across A -> B', (tester) async {
      final seeked = <int>[];
      Widget buildCanvas(String segId) => _wrap(
        InfinityFmCanvas(
          palette: MorandiPalette.slateMist,
          viewState: InfinityFmViewState(
            station: FmStation.defaultStations.first,
            tune: const MusicTuneConfig(customLyrics: ''),
            state: MusicPlaybackState.playing,
            segmentId: segId,
            positionMs: 4000,
            durationMs: 30000,
            seekableMs: 30000,
          ),
          onOpenTune: () {},
          onFavorite: () {},
          onSeekMs: seeked.add,
        ),
      );

      // 1. Tap down on A -> switch to B -> release (tapUp) sends 0 seeks.
      await tester.pumpWidget(buildCanvas('tap_a'));
      await tester.pump();
      final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
      final tapA = await tester.startGesture(
        Offset(barRect.left + barRect.width * 0.4, barRect.bottom - 18),
      );
      await tester.pumpWidget(buildCanvas('tap_b'));
      await tester.pump();
      await tapA.up();
      await tester.pump();
      expect(seeked, isEmpty);

      // 2. Press on A -> move below drag threshold -> switch to B -> cross threshold -> release sends 0 seeks.
      final preDrag = await tester.startGesture(
        Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
      );
      await preDrag.moveBy(const Offset(3, 0));
      await tester.pumpWidget(buildCanvas('predrag_b'));
      await tester.pump();
      await preDrag.moveBy(Offset(barRect.width * 0.5, 0));
      await preDrag.up();
      await tester.pump();
      expect(seeked, isEmpty);

      // 3. Drag BraunDotMatrixWave on A -> switch to B -> release sends 0 seeks.
      final waveRect = tester.getRect(find.byKey(const Key('music_dot_matrix_wave')));
      final waveDrag = await tester.startGesture(
        Offset(waveRect.left + waveRect.width * 0.2, waveRect.center.dy),
      );
      await waveDrag.moveBy(Offset(waveRect.width * 0.5, 0));
      await tester.pump();
      await tester.pumpWidget(buildCanvas('wave_b'));
      await tester.pump();
      await waveDrag.up();
      await tester.pump();
      expect(seeked, isEmpty);

      // 4. Fresh dot-matrix drag on B works normally.
      final freshWaveDrag = await tester.startGesture(
        Offset(waveRect.left + waveRect.width * 0.2, waveRect.center.dy),
      );
      await freshWaveDrag.moveBy(Offset(waveRect.width * 0.4, 0));
      await freshWaveDrag.up();
      await tester.pump();
      expect(seeked, hasLength(1));
    });

    test('continuous radio auto-takeover resolves favorite/cached lyrics and restores tune lyrics on fresh turn', () async {
      final tuneDraft = LyricDraft.builtInSamples[1];
      final favDraft = LyricDraft.builtInSamples[0];
      final fake = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          htpActive: true,
          modality: 'music',
        ),
      )
        ..musicFavorites = [
          MusicFavorite(
            id: 'fav_auto',
            title: 'Fav Vocal',
            presetId: 'lofi_piano',
            seed: 55,
            caption: 'vocal fav',
            durationMs: 28000,
            sizeBytes: 2048,
            createdAtMs: 1000,
            lyricId: favDraft.id,
            isVocal: true,
          ),
        ]
        ..musicSessionHistory = const MusicSessionHistory(
          lastTrackId: '',
          lastPositionMs: 0,
          tracks: [
            MusicCachedTrack(
              id: 'cached_auto_inst',
              title: 'Cached Inst',
              presetId: 'lofi_piano',
              seed: 77,
              caption: 'instrumental',
              durationMs: 28000,
              sizeBytes: 2048,
              createdAtMs: 1000,
              lyricId: null,
              isVocal: false,
            ),
          ],
        );

      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      await ctrl.applyTune(
        ctrl.tune.copyWith(customLyrics: tuneDraft.rawLyrics),
        startImmediately: true,
      );

      // Auto-takeover favorite replay (playingFavoriteId stays null!).
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'fav_auto',
          activeTrackSource: 'favorite',
          activeContinuousRadio: true,
          positionMs: 100,
          durationMs: 28000,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.playingFavoriteId, isNull);
      expect(ctrl.activeTrackSource, 'favorite');
      expect(
        InfinityFmViewState.fromController(ctrl).activeTrackLyrics,
        favDraft.rawLyrics,
      );

      // Auto-takeover instrumental cached replay (playingCachedId stays null!).
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'cached_auto_inst',
          handoffTargetSegmentId: 'cached_auto_inst',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          positionMs: 100,
          durationMs: 28000,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.playingCachedId, isNull);
      expect(ctrl.activeTrackSource, 'cached');
      expect(
        InfinityFmViewState.fromController(ctrl).activeTrackLyrics,
        isEmpty,
      );

      // Fresh generated segment restores tune.effectiveLyrics (activeTrackLyrics == null).
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fresh_next',
          handoffTargetSegmentId: 'seg_fresh_next',
          activeTrackSource: 'fresh',
          activeContinuousRadio: true,
          positionMs: 100,
          durationMs: 28000,
          eventSeq: 3,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(ctrl.activeTrackSource, 'fresh');
      final freshVs = InfinityFmViewState.fromController(ctrl);
      expect(freshVs.activeTrackLyrics, isNull);
      expect(freshVs.tune.effectiveLyrics, tuneDraft.rawLyrics);
      ctrl.dispose();
    });

    testWidgets('switching station with identical segmentId immediately resets monotonic latch', (tester) async {
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations[0],
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              segmentId: 'seg_same',
              stage: MusicGenStage.renderingFlow,
              stageCurrent: 80,
              stageTotal: 100,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      await tester.pump();
      expect(
        tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
        const [TriadLedState.done, TriadLedState.active, TriadLedState.idle],
      );

      // Same segmentId on a DIFFERENT station must reset latch immediately.
      await tester.pumpWidget(
        _wrap(
          InfinityFmCanvas(
            palette: MorandiPalette.lilacSmoke,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations[1],
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              segmentId: 'seg_same',
              stage: MusicGenStage.composingLm,
              stageCurrent: 10,
              stageTotal: 100,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      await tester.pump();
      expect(
        tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
        const [TriadLedState.active, TriadLedState.idle, TriadLedState.idle],
      );
    });

    test('fromController keeps default vocal & custom lyrics across resumeCandidate -> togglePlayPause', () async {
      final indieStation = FmStation.defaultStations.firstWhere(
        (st) => st.id == 'indie_vocal',
      );
      // 1. Default vocal resume (isVocal: true, lyricId: null) stays empty on neutralized stations.
      final fakeDefault = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          htpActive: true,
          modality: 'music',
        ),
      )..musicSessionHistory = const MusicSessionHistory(
          lastTrackId: 'trk_indie',
          lastPositionMs: 6000,
          tracks: [
            MusicCachedTrack(
              id: 'trk_indie',
              title: 'Twilight Hum',
              presetId: 'indie_vocal',
              seed: 101,
              caption: 'vocal indie',
              durationMs: 28000,
              sizeBytes: 1024,
              createdAtMs: 1000,
              lyricId: null,
              isVocal: true,
            ),
          ],
        );
      final ctrlDefault = MusicRadioController(bridge: fakeDefault);
      await ctrlDefault.activate();
      expect(ctrlDefault.resumeCandidate?.id, 'trk_indie');
      final vsBefore = InfinityFmViewState.fromController(ctrlDefault);
      expect(indieStation.defaultLyrics, isEmpty);
      expect(vsBefore.activeTrackLyrics, isEmpty);

      await ctrlDefault.togglePlayPause();
      expect(ctrlDefault.resumeCandidate, isNull);
      expect(ctrlDefault.playingCachedId, 'trk_indie');
      final vsAfter = InfinityFmViewState.fromController(ctrlDefault);
      expect(vsAfter.activeTrackLyrics, isEmpty);
      ctrlDefault.dispose();

      // 2. Custom lyric resume resolves from lyricsNotebook and survives togglePlayPause.
      final builtInDraft = LyricDraft.builtInSamples.first;
      final fakeCustom = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          htpActive: true,
          modality: 'music',
        ),
      )..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_custom',
          lastPositionMs: 3000,
          tracks: [
            MusicCachedTrack(
              id: 'trk_custom',
              title: 'Custom Ballad',
              presetId: 'lofi_piano',
              seed: 202,
              caption: 'ballad',
              durationMs: 28000,
              sizeBytes: 1024,
              createdAtMs: 1000,
              lyricId: builtInDraft.id,
              isVocal: true,
            ),
          ],
        );
      final ctrlCustom = MusicRadioController(bridge: fakeCustom);
      await ctrlCustom.activate();
      expect(
        InfinityFmViewState.fromController(ctrlCustom).activeTrackLyrics,
        builtInDraft.rawLyrics,
      );
      await ctrlCustom.togglePlayPause();
      expect(ctrlCustom.resumeCandidate, isNull);
      expect(ctrlCustom.playingCachedId, 'trk_custom');
      expect(
        InfinityFmViewState.fromController(ctrlCustom).activeTrackLyrics,
        builtInDraft.rawLyrics,
      );
      ctrlCustom.dispose();

      // 3. Instrumental cached resume stays empty even if tune has unrelated lyrics.
      final fakeInst = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          htpActive: true,
          modality: 'music',
        ),
      )..musicSessionHistory = const MusicSessionHistory(
          lastTrackId: 'trk_inst',
          lastPositionMs: 2000,
          tracks: [
            MusicCachedTrack(
              id: 'trk_inst',
              title: 'Rain Piano',
              presetId: 'lofi_piano',
              seed: 303,
              caption: 'instrumental',
              durationMs: 28000,
              sizeBytes: 1024,
              createdAtMs: 1000,
              lyricId: null,
              isVocal: false,
            ),
          ],
        );
      final ctrlInst = MusicRadioController(bridge: fakeInst);
      await ctrlInst.activate();
      expect(
        InfinityFmViewState.fromController(ctrlInst).activeTrackLyrics,
        isEmpty,
      );
      await ctrlInst.togglePlayPause();
      expect(
        InfinityFmViewState.fromController(ctrlInst).activeTrackLyrics,
        isEmpty,
      );
      ctrlInst.dispose();
    });
  });
}
