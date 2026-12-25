import 'dart:async';
import 'dart:ui' as ui;

import 'package:flutter/services.dart';

import 'package:bellbird/core/design/braun_crystal_progress_bar.dart';
import 'package:bellbird/core/design/braun_linear_scale.dart';
import 'package:bellbird/core/design/braun_script_stage.dart';
import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/features/infinity_fm/player/braun_dot_matrix_wave.dart';
import 'package:bellbird/features/infinity_fm/player/braun_radio_tune_choreography.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_onboarding_page.dart';
import 'package:bellbird/features/infinity_fm/studio/lyric_stationery_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:flutter/semantics.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

double _contrastRatio(Color a, Color b) {
  final la = a.computeLuminance();
  final lb = b.computeLuminance();
  final hi = la > lb ? la : lb;
  final lo = la > lb ? lb : la;
  return (hi + 0.05) / (lo + 0.05);
}

Widget _app({
  required Widget home,
  Locale locale = const Locale('zh', 'CN'),
  double textScale = 1.0,
  bool disableAnimations = false,
}) {
  return MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    builder: (context, child) {
      final base = MediaQuery.of(context);
      return MediaQuery(
        data: base.copyWith(
          textScaler: TextScaler.linear(textScale),
          disableAnimations: disableAnimations,
        ),
        child: child!,
      );
    },
    home: home,
  );
}

void main() {
  group('1. PlayerSymbol.pin', () {
    testWidgets('paints cleanly on dark and light shells with zero exceptions', (
      tester,
    ) async {
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(recorder);
      for (final pal in [MorandiPalette.slateMist, MorandiPalette.oatKhaki]) {
        await tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: PlayerIcon(PlayerSymbol.pin, color: pal.accent, size: 20),
          ),
        );
        final paint = tester.widget<CustomPaint>(
          find.descendant(
            of: find.byType(PlayerIcon),
            matching: find.byType(CustomPaint),
          ),
        );
        paint.painter!.paint(canvas, const Size(20, 20));
      }
      recorder.endRecording().dispose();
      expect(tester.takeException(), isNull);
    });
  });

  group('2. Unified Screen 18, FmStationReadiness & Semantics', () {
    testWidgets(
      'openBandDirectory routes directly to unified radio_tune_sheet without Screen 17',
      (tester) async {
        final bridge = FakeVoicePlatformBridge();
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        final lang = AppLanguageController();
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
          _app(
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        coordinator.openBandDirectory();
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);
        expect(find.byKey(const Key('fm_band_directory_sheet')), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'BraunFmRuler paints ready/cold/loading markers cleanly and exposes Semantics onIncrease/onDecrease stepping',
      (tester) async {
        final semanticsHandle = tester.ensureSemantics();
        try {
          FmStation? selected = FmStation.defaultStations[1]; // rainy_jazz (91.8)
        final readiness = {
          'lofi_piano': FmStationReadiness.ready,
          'rainy_jazz': FmStationReadiness.loading,
          'morning_folk': FmStationReadiness.cold,
          'focus_ambient': FmStationReadiness.ready,
        };
        await tester.pumpWidget(
          _app(
            home: StatefulBuilder(
              builder: (ctx, setState) => Scaffold(
                body: SizedBox(
                  width: 320,
                  child: BraunFmRuler(
                    palette: MorandiPalette.slateMist,
                    frequencyMhz: selected!.frequencyMhz,
                    stations: FmStation.defaultStations,
                    activeStationId: selected!.id,
                    stationReadiness: readiness,
                    onSelectStation: (st) => setState(() => selected = st),
                  ),
                ),
              ),
            ),
          ),
        );

        final customPaint = tester.widget<CustomPaint>(
          find.descendant(
            of: find.byType(BraunFmRuler),
            matching: find.byType(CustomPaint),
          ),
        );
        final recorder = ui.PictureRecorder();
        customPaint.painter!.paint(Canvas(recorder), const Size(320, 46));
        recorder.endRecording().dispose();

        // Verify Semantics slider stepping forward & backward across stations.
        final semNode = tester.getSemantics(find.byType(BraunFmRuler));
        expect(semNode.flagsCollection.isSlider, isTrue);
        expect(semNode.value, contains('91.8'));
        final owner = semNode.owner!;
        owner.performAction(semNode.id, SemanticsAction.increase);
        await tester.pump();
        expect(selected?.id, equals('morning_folk'));
        owner.performAction(semNode.id, SemanticsAction.decrease);
        await tester.pump();
        expect(selected?.id, equals('rainy_jazz'));

        // Also verify RadioComposerHooks carries stationReadiness through to BraunFmRuler.
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.oatKhaki,
                    currentTune: const MusicTuneConfig(),
                    hooks: RadioComposerHooks(stationReadiness: readiness),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();
        final ruler = tester.widget<BraunStationWheel>(
          find.byType(BraunStationWheel),
        );
        expect(ruler.stationReadiness, equals(readiness));
        expect(tester.takeException(), isNull);
        } finally {
          semanticsHandle.dispose();
        }
      },
    );
  });

  group('3. Guided Songwriting Sheet (写一首歌)', () {
    testWidgets(
      'empty start seeds verse + chorus, disables Start Singing until typed, blocks swipe/barrier dismiss, and preserves lyrics on save failure',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1136);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        LyricStationeryResult? lastResult;
        var closeCount = 0;
        var saveShouldSucceed = true;
        var saveCalls = 0;

        await tester.pumpWidget(
          _app(
            textScale: 1.35,
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_write'),
                  onPressed: () async {
                    lastResult = await showLyricStationerySheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      initialTitle: '',
                      initialRawLyrics: '',
                      liveAudioHint: 'FM 91.8 轻播中 · 关闭自动存草稿',
                      estimateDurationLabel: (raw) =>
                          raw.trim().isEmpty ? null : '约 00:32',
                      onSaveDraft: (_) async {
                        saveCalls++;
                        return saveShouldSucceed;
                      },
                    );
                    closeCount++;
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );

        // Open fresh sheet at 320x568 @ 1.35x -> check guided defaults & disabled CTA.
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        expect(find.text('写一首歌'), findsOneWidget);
        expect(find.text('01 · 主歌'), findsOneWidget);
        expect(find.text('02 · 副歌'), findsOneWidget);
        expect(find.text('铺陈画面与情绪…'), findsOneWidget);
        expect(find.text('最想唱出的高潮…'), findsOneWidget);
        expect(find.byKey(const Key('lyric_live_audio_hint')), findsOneWidget);
        expect(find.text('仅存入词稿'), findsNothing);
        expect(find.byKey(const Key('stationery_save_only_btn')), findsNothing);
        expect(find.text('开始唱'), findsOneWidget);
        expect(tester.takeException(), isNull);

        // P2-4: tapping Start Singing when empty MUST NOT close or emit result.
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(closeCount, 0);
        expect(saveCalls, 0);

        // Append verse + chorus blocks.
        await tester.ensureVisible(find.byKey(const Key('lyric_add_verse_btn')));
        await tester.tap(find.byKey(const Key('lyric_add_verse_btn')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.byKey(const Key('lyric_add_chorus_btn')));
        await tester.tap(find.byKey(const Key('lyric_add_chorus_btn')));
        await tester.pumpAndSettle();
        expect(find.text('03 · 主歌'), findsOneWidget);
        expect(find.text('04 · 副歌'), findsOneWidget);

        // Closing empty sheet via back button pops null.
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        expect(closeCount, 1);
        expect(lastResult, isNull);

        // Re-open, type lyrics -> P1-1: barrier tap & swipe down MUST NOT dismiss.
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '晚风掠过阳台的灯',
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_duration_estimate')), findsOneWidget);
        expect(find.text('约 00:32'), findsOneWidget);

        // Barrier tap at top of screen & downward drag must keep sheet open.
        await tester.tapAt(const Offset(160, 8));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        await tester.drag(
          find.byKey(const Key('lyric_stationery_sheet')),
          const Offset(0, 420),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(closeCount, 1);

        // P1-2: X opens 2-option confirm sheet; choosing Save as Draft on failed save keeps sheet open, preserves typed text, and shows danger error + discard link.
        saveShouldSucceed = false;
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_close_confirm_sheet')), findsOneWidget);
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();
        expect(closeCount, 1);
        expect(saveCalls, 1);
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(find.byKey(const Key('lyric_save_error')), findsOneWidget);
        final errText = tester.widget<Text>(find.byKey(const Key('lyric_save_error')));
        expect(errText.style?.color, equals(MorandiPalette.slateMist.danger));
        expect(find.text('晚风掠过阳台的灯'), findsOneWidget);
        expect(find.byKey(const Key('lyric_discard_btn')), findsOneWidget);

        // Retry with succeeding save via X -> Save as Draft.
        saveShouldSucceed = true;
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_close_confirm_sheet')), findsOneWidget);
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();
        expect(closeCount, 2);
        expect(saveCalls, 2);
        expect(lastResult, isNotNull);
        expect(lastResult!.saveAndSing, isFalse);
        expect(lastResult!.rawLyrics, contains('晚风掠过阳台的灯'));

        // Re-open, type chorus -> Start Singing succeeds and returns saveAndSing: true.
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_1')),
          '此刻只听见你轻轻唱',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(closeCount, 3);
        expect(lastResult, isNotNull);
        expect(lastResult!.saveAndSing, isTrue);
        expect(lastResult!.rawLyrics, contains('[chorus]'));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'R2 P1 & P2-3: freezes all editing during pending Completer<bool> save and keeps Start Singing disabled for instrumental-only draft',
      (tester) async {
        // 1. Instrumental-only draft MUST keep Start Singing disabled.
        LyricStationeryResult? instrumentalRes;
        var instrumentalClosed = false;
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_inst'),
                  onPressed: () async {
                    instrumentalRes = await showLyricStationerySheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      initialTitle: 'Interlude',
                      initialRawLyrics: '[instrumental]',
                    );
                    instrumentalClosed = true;
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_inst')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(instrumentalClosed, isFalse);
        expect(instrumentalRes, isNull);
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_close_confirm_sheet')), findsOneWidget);
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();

        // 2. Pending save freezes fields & blocks section mutations until Completer resolves.
        final saveCompleter = Completer<bool>();
        LyricStationeryResult? savedPayload;
        LyricStationeryResult? poppedResult;
        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: TextButton(
                  key: const Key('open_pending'),
                  onPressed: () async {
                    poppedResult = await showLyricStationerySheet(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      initialTitle: '夜雨',
                      initialRawLyrics: '[verse]\n雨落在窗台',
                      onSaveDraft: (res) {
                        savedPayload = res;
                        return saveCompleter.future;
                      },
                    );
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_pending')));
        await tester.pumpAndSettle();

        // Open section kind menu right before saving to verify it closes &
        // cannot be activated via keyboard Tab + Enter while save is pending.
        await tester.tap(find.byKey(const Key('stationery_margin_0')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('stationery_pick_chorus')), findsOneWidget);

        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();
        expect(savedPayload, isNotNull);
        expect(poppedResult, isNull);
        expect(find.byKey(const Key('stationery_pick_chorus')), findsNothing);

        // Keyboard Tab + Enter while saving must NOT mutate blocks or add sections.
        await tester.sendKeyEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pump();
        expect(find.byKey(const Key('stationery_block_field_1')), findsNothing);
        expect(find.byKey(const Key('stationery_interlude_1')), findsNothing);

        // Title and block TextFields must be readOnly while save is pending.
        final titleTf = tester.widget<TextField>(
          find.descendant(
            of: find.byKey(const Key('stationery_title_field')),
            matching: find.byType(TextField),
          ),
        );
        final blockTf = tester.widget<TextField>(
          find.byKey(const Key('stationery_block_field_0')),
        );
        expect(titleTf.readOnly, isTrue);
        expect(blockTf.readOnly, isTrue);

        // Tapping add-verse while saving must be absorbed (no block mutation).
        await tester.tap(
          find.byKey(const Key('lyric_add_verse_btn')),
          warnIfMissed: false,
        );
        await tester.pump();
        expect(find.byKey(const Key('stationery_block_field_1')), findsNothing);

        // Completing save pops the exact frozen snapshot.
        saveCompleter.complete(true);
        await tester.pumpAndSettle();
        expect(poppedResult, isNotNull);
        expect(poppedResult!.rawLyrics, equals(savedPayload!.rawLyrics));
        expect(poppedResult!.title, equals('夜雨'));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'R2 P2-2: dense 0.2 MHz custom stations paint staggered markers cleanly at 276dp without dropping any',
      (tester) async {
        final denseStations = [
          for (var i = 0; i < 4; i++)
            FmStation(
              id: 'custom_$i',
              frequencyMhz: 93.0 + i * 0.2,
              customName: '台$i',
              caption: 'test',
              bpm: 90,
              keyscale: 'C major',
              paletteIndex: i,
              isBuiltIn: false,
            ),
        ];
        final readiness = {
          'custom_0': FmStationReadiness.ready,
          'custom_1': FmStationReadiness.cold,
          'custom_2': FmStationReadiness.loading,
          'custom_3': FmStationReadiness.ready,
        };
        final selectedIds = <String>[];
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: SizedBox(
                width: 276,
                child: BraunFmRuler(
                  palette: MorandiPalette.slateMist,
                  frequencyMhz: 93.2,
                  stations: denseStations,
                  activeStationId: 'custom_1',
                  stationReadiness: readiness,
                  onSelectStation: (st) => selectedIds.add(st.id),
                ),
              ),
            ),
          ),
        );

        // Verify mathematical >= 14.0dp pairwise clearance across ALL 4 markers.
        final layout = BraunFmRuler.computeMarkerLayout(
          stations: denseStations,
          width: 276,
          activeStationId: 'custom_1',
          stationReadiness: readiness,
        );
        expect(layout.length, equals(4));
        for (var i = 0; i < layout.length; i++) {
          for (var j = i + 1; j < layout.length; j++) {
            final dist = (layout[i].center - layout[j].center).distance;
            expect(
              dist,
              greaterThanOrEqualTo(14.0),
              reason:
                  '${layout[i].station.id} (${layout[i].center}) vs '
                  '${layout[j].station.id} (${layout[j].center}) distance $dist < 14dp',
            );
          }
        }

        // Verify tapping each non-active rendered marker hits THAT EXACT station.
        final rulerTopLeft = tester.getTopLeft(find.byType(BraunFmRuler));
        for (final item in layout) {
          if (item.station.id == 'custom_1') continue;
          selectedIds.clear();
          await tester.tapAt(rulerTopLeft + item.center);
          await tester.pump();
          expect(selectedIds, equals([item.station.id]));
        }

        final paint = tester.widget<CustomPaint>(
          find.descendant(
            of: find.byType(BraunFmRuler),
            matching: find.byType(CustomPaint),
          ),
        );
        final recorder = ui.PictureRecorder();
        paint.painter!.paint(Canvas(recorder), const Size(276, 46));
        recorder.endRecording().dispose();
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('4. FirstTimeStationOnboardingPage', () {
    testWidgets(
      'has no duplicate ruler, respects languageController, clears AA on eyebrow, previews palettes, and fires onLoadStation',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1136);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final lang = AppLanguageController();
        FmStation? loaded;
        var settingsTapped = 0;

        await tester.pumpWidget(
          _app(
            locale: const Locale('zh', 'CN'),
            textScale: 1.35,
            home: FirstTimeStationOnboardingPage(
              languageController: lang,
              onLoadStation: (st) => loaded = st,
              onOpenSettings: () => settingsTapped++,
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(BraunFmRuler), findsNothing);
        expect(find.byType(BraunLinearScale), findsNothing);
        expect(find.text('先挑一个频段'), findsOneWidget);
        expect(find.text('FM 88.4'), findsOneWidget);
        expect(find.byKey(const Key('fm_onboarding_load_btn')), findsOneWidget);

        // P2-1: eyebrow clears WCAG AA >= 4.5:1 on slateMist.surfaceTop.
        final eyebrow = tester.widget<Text>(find.text('Bellbird · Infinity FM'));
        expect(
          eyebrow.style?.color,
          equals(MorandiPalette.slateMist.inkSecondary),
        );
        expect(
          _contrastRatio(
            eyebrow.style!.color!,
            MorandiPalette.slateMist.surfaceTop,
          ),
          greaterThanOrEqualTo(4.5),
        );

        // P2-2: AppLanguageScope sits above Builder so languageController updates copy live.
        lang.setPreference(AppLanguage.en);
        await tester.pumpAndSettle();
        expect(find.text('Pick a station first'), findsOneWidget);
        expect(find.text('Load station'), findsOneWidget);
        lang.setPreference(AppLanguage.zh);
        await tester.pumpAndSettle();
        expect(find.text('先挑一个频段'), findsOneWidget);

        // Tap settings gear.
        await tester.tap(find.byKey(const Key('fm_onboarding_settings_btn')));
        expect(settingsTapped, 1);

        // Switch to light aluminum morning_folk (FM 95.2) -> preview updates, 0 loads yet.
        final folkRow = find.byKey(
          const Key('fm_onboarding_station_morning_folk'),
        );
        await tester.ensureVisible(folkRow);
        await tester.tap(folkRow);
        await tester.pumpAndSettle();
        expect(find.text('FM 95.2'), findsOneWidget);
        expect(loaded, isNull);
        final scaffold = tester.widget<Scaffold>(
          find.byKey(const Key('fm_onboarding_page')),
        );
        expect(
          scaffold.backgroundColor,
          equals(MorandiPalette.oatKhaki.surfaceBottom),
        );
        expect(tester.takeException(), isNull);

        // Confirm CTA fires onLoadStation with selected station.
        await tester.tap(find.byKey(const Key('fm_onboarding_load_btn')));
        await tester.pumpAndSettle();
        expect(loaded?.id, equals('morning_folk'));
      },
    );
  });

  group('5. BraunRadioTuneChoreography (4-Act Quantized Motion)', () {
    test('painter renders cleanly across all 4 acts and post-bloom breathe on dark and light shells', () {
      for (final pal in [
        MorandiPalette.slateMist,
        MorandiPalette.celadonPorcelain,
      ]) {
        for (final t in [0.10, 0.38, 0.52, 0.75, 1.0]) {
          final painter = BraunRadioTuneChoreographyPainter(
            palette: pal,
            fromFrequencyMhz: 88.4,
            targetFrequencyMhz: 91.8,
            staticProgress: t,
            staticBreathePhase: t >= 1.0 ? 1.57 : 0.0,
          );
          final recorder = ui.PictureRecorder();
          painter.paint(Canvas(recorder), const Size(320, 156));
          recorder.endRecording().dispose();
        }
      }
      expect(BraunRadioTuneChoreographyPainter.carrierStrokeWidth, equals(1.2));
    });

    testWidgets(
      'enforces strict 70ms throttle on every tick, stays pinned at full matrix past 12s, stops on active=false, and respects disableAnimations',
      (tester) async {
        await tester.pumpWidget(
          _app(
            disableAnimations: false,
            home: const Scaffold(
              body: BraunRadioTuneChoreography(
                palette: MorandiPalette.slateMist,
                fromFrequencyMhz: 88.4,
                targetFrequencyMhz: 91.8,
                active: true,
              ),
            ),
          ),
        );

        final state = tester.state<BraunRadioTuneChoreographyState>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(state.isTicking, isTrue);
        expect(
          find.byKey(const Key('radio_tune_choreography_boundary')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('radio_tuning_write_song_btn')),
          findsNothing,
        );
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);

        // P1-3 + R2 P2-1: Strict >= 70000us throttle with zero ms rounding or bypasses.
        final baselineCount = state.repaintCount;
        state.handleTickForTest(const Duration(microseconds: 70999));
        expect(state.repaintCount, equals(baselineCount + 1));
        state.handleTickForTest(const Duration(microseconds: 140000));
        // Delta is 69001us (< 70000us): MUST NOT repaint even though ms delta is 70ms!
        expect(state.repaintCount, equals(baselineCount + 1));
        state.handleTickForTest(const Duration(microseconds: 140999));
        // Delta is exactly 70000us: MUST repaint!
        expect(state.repaintCount, equals(baselineCount + 2));

        // Balanced 18s cycle: at 9.0s mid-Act IIb, past 18s pinned at 1.0 forever.
        state.handleTickForTest(const Duration(milliseconds: 9000));
        expect(state.currentProgress, closeTo(0.5, 0.01));
        state.handleTickForTest(const Duration(milliseconds: 18400));
        expect(state.currentProgress, equals(1.0));
        final phase1 = state.currentBreathePhase;
        state.handleTickForTest(const Duration(milliseconds: 19200));
        expect(state.currentProgress, equals(1.0));
        final phase2 = state.currentBreathePhase;
        expect(phase2, isNot(equals(phase1)));

        // Flip active -> false (playback starts): ticker MUST stop immediately (0 fps).
        await tester.pumpWidget(
          _app(
            disableAnimations: false,
            home: const Scaffold(
              body: BraunRadioTuneChoreography(
                palette: MorandiPalette.slateMist,
                fromFrequencyMhz: 88.4,
                targetFrequencyMhz: 91.8,
                active: false,
              ),
            ),
          ),
        );
        expect(state.isTicking, isFalse);
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);

        // Respect MediaQuery(disableAnimations: true): zero ticking from start.
        await tester.pumpWidget(
          _app(
            disableAnimations: true,
            home: const Scaffold(
              body: BraunRadioTuneChoreography(
                palette: MorandiPalette.oatKhaki,
                fromFrequencyMhz: 88.4,
                targetFrequencyMhz: 95.2,
                active: true,
              ),
            ),
          ),
        );
        final reducedState = tester.state<BraunRadioTuneChoreographyState>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(reducedState.isTicking, isFalse);
        expect(reducedState.currentProgress, equals(1.0));
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('6. InfinityFmCanvas Step 2B Seams', () {
    testWidgets(
      'cold generating renders BraunRadioTuneChoreography with slim progress strip and no crystal bar, then swaps to 0fps hero on play',
      (tester) async {
        final station = FmStation.byId('rainy_jazz');
        await tester.pumpWidget(
          _app(
            disableAnimations: true,
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: MusicTuneConfig(presetId: station.id),
                  state: MusicPlaybackState.generating,
                  stage: MusicGenStage.renderingFlow,
                  stageCurrent: 58,
                  stageTotal: 100,
                  generationProgress: 0.117,
                  positionMs: 0,
                ),
                previousFrequencyMhz: 88.4,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        // Wave 8D: cold-tuning hides crystal progress bar, skip & write-song CTAs, shows slim monotonic strip.
        expect(find.byType(BraunRadioTuneChoreography), findsOneWidget);
        expect(
          find.byKey(const Key('radio_tuning_write_song_btn')),
          findsNothing,
        );
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('radio_tuning_progress_pct')),
          findsOneWidget,
        );
        // Weighted progress: 0.03 + 0.15 * 0.58 = 0.117 -> 12%.
        expect(find.text('12%'), findsOneWidget);
        expect(find.byType(BraunCrystalProgressBar), findsNothing);
        expect(find.byKey(const Key('music_stage_stepper')), findsNothing);
        expect(find.textContaining('58%'), findsNothing);

        // Once playback begins, choreography unmounts -> static 0 fps BraunDotMatrixWave + crystal bar.
        await tester.pumpWidget(
          _app(
            disableAnimations: true,
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: MusicTuneConfig(presetId: station.id),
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
        expect(find.byType(BraunRadioTuneChoreography), findsNothing);
        expect(find.byType(BraunDotMatrixWave), findsOneWidget);
        expect(find.byType(BraunCrystalProgressBar), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'vocal stage shows clean separated title header and bare 22px Lock toggle above BraunScriptStage with zero Take bar',
      (tester) async {
        var unpinned = 0;
        final station = FmStation.byId('indie_vocal');
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: MusicTuneConfig(
                    presetId: station.id,
                    customLyrics: '[verse]\n晚风吹过街角\n[chorus]\n灯光轻轻亮起',
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 5000,
                  durationMs: 28000,
                  seekableMs: 18000,
                  isLockedOneShot: true,
                ),
                pinnedLyricTitle: '末班车',
                onUnpinLyric: () => unpinned++,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );

        expect(find.byType(BraunScriptStage), findsOneWidget);
        expect(find.byKey(const Key('music_lyric_lock_btn')), findsOneWidget);
        expect(find.byKey(const Key('music_lyric_header_hairline')), findsNothing);
        expect(find.text('末班车'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(find.textContaining('主歌'), findsNothing);
        expect(
          find.byWidgetPredicate(
            (w) =>
                w is PlayerIcon &&
                w.symbol == PlayerSymbol.lock &&
                w.size == 22 &&
                w.color == station.palette.ink,
          ),
          findsOneWidget,
        );
        expect(find.textContaining('Take'), findsNothing);

        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        expect(unpinned, 1);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'thermalCooldownBlocked renders quiet grille, warning triad, and switch-to-cached link',
      (tester) async {
        var switched = 0;
        final station = FmStation.byId('lofi_piano');
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: MusicTuneConfig(presetId: station.id),
                  state: MusicPlaybackState.idle,
                ),
                thermalCooldownBlocked: true,
                onSwitchToCachedStation: () => switched++,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );

        expect(find.byType(BraunDotMatrixWave), findsOneWidget);
        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsOneWidget,
        );
        expect(find.text('机身偏热 · 等待降温'), findsOneWidget);
        final triad = tester.widget<BraunSignalTriad>(
          find.byType(BraunSignalTriad),
        );
        expect(triad.colorOverride, equals(station.palette.warning));

        await tester.tap(find.byKey(const Key('music_thermal_switch_cached_btn')));
        expect(switched, 1);
        expect(tester.takeException(), isNull);
      },
    );
  });
}
