import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/services.dart';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/diagnostics/benchmark_widgets.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_sheets.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/features/voice_studio/role_editor.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter/rendering.dart' show RenderParagraph;
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

Widget _wrap(
  Widget child, {
  Locale locale = const Locale('zh', 'CN'),
  MediaQueryData? mediaQuery,
  String? fontFamily,
}) => MaterialApp(
  locale: locale,
  theme: fontFamily == null ? null : ThemeData(fontFamily: fontFamily),
  localizationsDelegates: AppStrings.localizationsDelegates,
  supportedLocales: AppStrings.supportedLocales,
  builder: mediaQuery == null
      ? null
      : (context, appChild) => MediaQuery(data: mediaQuery, child: appChild!),
  home: child,
);

Future<String?> _loadRealCjkFont() async {
  final regularFile = File(
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
  );
  if (!regularFile.existsSync()) return null;
  final fontsUpdated = Completer<void>();
  void onFontsChanged() {
    if (!fontsUpdated.isCompleted) fontsUpdated.complete();
  }
  PaintingBinding.instance.systemFonts.addListener(onFontsChanged);
  try {
    final loader = FontLoader('NotoSansCJK');
    loader.addFont(
      Future.value(ByteData.sublistView(regularFile.readAsBytesSync())),
    );
    final boldFile = File('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc');
    if (boldFile.existsSync()) {
      loader.addFont(
        Future.value(ByteData.sublistView(boldFile.readAsBytesSync())),
      );
    }
    await loader.load();
    await fontsUpdated.future.timeout(
      const Duration(milliseconds: 500),
      onTimeout: () {},
    );
  } finally {
    PaintingBinding.instance.systemFonts.removeListener(onFontsChanged);
  }
  return 'NotoSansCJK';
}

double _contrastRatio(Color a, Color b) {
  final l1 = a.computeLuminance();
  final l2 = b.computeLuminance();
  final hi = l1 > l2 ? l1 : l2;
  final lo = l1 > l2 ? l2 : l1;
  return (hi + 0.05) / (lo + 0.05);
}

void main() {
  group('Wave 6D 24-screen polish', () {
    testWidgets(
      'Screen 17: FM band directory uses short Edit copy and keeps active title on 1 line at 390dp',
      (tester) async {
        tester.view.physicalSize = const Size(780, 1688);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final fontFamily = await tester.runAsync(_loadRealCjkFont);
        await tester.pump();

        await tester.pumpWidget(
          _wrap(
            fontFamily: fontFamily,
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showFmBandDirectorySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    stations: FmStation.defaultStations,
                    activeStationId: 'lofi_piano',
                    onSelect: (_) {},
                    onEdit: (_) {},
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        expect(find.textContaining('编辑角色'), findsNothing);
        expect(find.text('编辑 ›'), findsWidgets);
        expect(find.text('当前'), findsOneWidget);

        final editBtn = find.byKey(const Key('fm_band_edit_lofi_piano'));
        final editSize = tester.getSize(editBtn);
        expect(editSize.width, greaterThanOrEqualTo(48));
        expect(editSize.height, greaterThanOrEqualTo(48));

        final titleFinder = find.text('FM 88.4 · 深夜钢琴 · Lo-Fi');
        expect(titleFinder, findsOneWidget);
        final titleSize = tester.getSize(titleFinder);
        final titleWidget = tester.widget<Text>(titleFinder);
        final fontSize = titleWidget.style?.fontSize ?? 15.5;
        final rp = tester.renderObject<RenderParagraph>(titleFinder);
        expect(titleWidget.maxLines, 1);
        expect(titleSize.height, lessThan(fontSize * 2));
        if (fontFamily != null) {
          // Real NotoSansCJK (~203dp natural width) fits completely unclipped.
          expect(rp.didExceedMaxLines, isFalse);
        } else {
          // Fallback Ahem font uses 1em/glyph; ensure ample slot width >= 220dp.
          expect(titleSize.width, greaterThanOrEqualTo(220));
        }
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Screen 10: RoleEditor prompt guide uses zero-pill horizontal strip and keeps record action visible',
      (tester) async {
        tester.view.physicalSize = const Size(780, 1688);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final api = FakeRoles();
        final bridge = FakeVoicePlatformBridge();
        const catalog = RoleCatalog(
          [],
          '',
          true,
          canDesignAnchor: true,
        );

        await tester.pumpWidget(
          _wrap(
            Scaffold(
              body: RoleEditor(
                api: api,
                bridge: bridge,
                palette: MorandiPalette.oatKhaki,
                catalog: catalog,
                sentence: '你好世界',
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final guide = find.byKey(const Key('role_prompt_guide'));
        expect(guide, findsOneWidget);

        // Zero filled capsule pills inside the prompt guide.
        final containers = tester.widgetList<Container>(
          find.descendant(of: guide, matching: find.byType(Container)),
        );
        for (final c in containers) {
          final dec = c.decoration;
          if (dec is BoxDecoration) {
            expect(dec.borderRadius, isNull);
            expect(dec.color, isNull);
          }
        }

        // Single-row horizontal scroll strip (height 36dp).
        final scroll = tester.widget<SingleChildScrollView>(
          find.descendant(
            of: guide,
            matching: find.byType(SingleChildScrollView),
          ),
        );
        expect(scroll.scrollDirection, Axis.horizontal);

        // Both record AND import actions sit 100% visible above Save on 390x844.
        final recordRect = tester.getRect(find.byKey(const Key('role_record')));
        final importRect = tester.getRect(find.byKey(const Key('role_import')));
        final saveRect = tester.getRect(find.byKey(const Key('role_save')));
        expect(recordRect.bottom, lessThan(saveRect.top));
        expect(importRect.bottom, lessThan(saveRect.top));
        final scrollRect = tester.getRect(
          find.descendant(
            of: find.byType(BraunSheetScaffold),
            matching: find.byType(SingleChildScrollView),
          ).first,
        );
        expect(recordRect.bottom, lessThanOrEqualTo(scrollRect.bottom));
        expect(importRect.bottom, lessThanOrEqualTo(scrollRect.bottom));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Screen 10: RoleEditor has zero overflow at 320x568 @ 1.35x text scale',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1136);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final api = FakeRoles();
        final bridge = FakeVoicePlatformBridge();
        const catalog = RoleCatalog([], '', true, canDesignAnchor: true);

        await tester.pumpWidget(
          _wrap(
            mediaQuery: const MediaQueryData(
              size: Size(320, 568),
              textScaler: TextScaler.linear(1.35),
            ),
            Scaffold(
              body: RoleEditor(
                api: api,
                bridge: bridge,
                palette: MorandiPalette.oatKhaki,
                catalog: catalog,
                sentence: '你好世界',
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('role_prompt_guide')), findsOneWidget);
        expect(find.byKey(const Key('role_record')), findsOneWidget);
        expect(find.byKey(const Key('role_import')), findsOneWidget);
        expect(find.byKey(const Key('role_save')), findsOneWidget);
        final scrollRect = tester.getRect(
          find.descendant(
            of: find.byType(BraunSheetScaffold),
            matching: find.byType(SingleChildScrollView),
          ).first,
        );
        final recordRect = tester.getRect(find.byKey(const Key('role_record')));
        final importRect = tester.getRect(find.byKey(const Key('role_import')));
        final saveRect = tester.getRect(find.byKey(const Key('role_save')));
        expect(recordRect.bottom, lessThanOrEqualTo(scrollRect.bottom));
        expect(importRect.bottom, lessThanOrEqualTo(scrollRect.bottom));
        expect(recordRect.bottom, lessThan(saveRect.top));
        expect(importRect.bottom, lessThan(saveRect.top));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Screen 19: BraunPaletteDots renders balanced 4x2 symmetric swatch grid',
      (tester) async {
        int selected = 1;
        await tester.pumpWidget(
          _wrap(
            Scaffold(
              body: SizedBox(
                width: 340,
                child: StatefulBuilder(
                  builder: (_, setState) => BraunPaletteDots(
                    palette: MorandiPalette.slateMist,
                    selectedIndex: selected,
                    onSelect: (i) => setState(() => selected = i),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final row1Ys = [
          for (var i = 0; i < 4; i++)
            tester.getCenter(find.byKey(Key('station_palette_dot_$i'))).dy,
        ];
        final row2Ys = [
          for (var i = 4; i < 8; i++)
            tester.getCenter(find.byKey(Key('station_palette_dot_$i'))).dy,
        ];
        for (final y in row1Ys) {
          expect(y, closeTo(row1Ys.first, 0.5));
        }
        for (final y in row2Ys) {
          expect(y, closeTo(row2Ys.first, 0.5));
        }
        expect(row2Ys.first, greaterThan(row1Ys.first));
        for (var i = 0; i < 8; i++) {
          final size = tester.getSize(find.byKey(Key('station_palette_dot_$i')));
          expect(size.width, 44);
          expect(size.height, 44);
        }
      },
    );

    testWidgets(
      'Screen 18: Composer shows Sound prompt label and hides stray dash when probeRecords is empty',
      (tester) async {
        tester.view.physicalSize = const Size(780, 1688);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _wrap(
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    hooks: const RadioComposerHooks(),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        expect(find.text('声音描述'), findsOneWidget);
        expect(find.byKey(const Key('radio_probe_rtf_readout')), findsNothing);
        expect(find.text('—'), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Screen 18: Composer keeps stationery row unclipped above Generate divider at 390x844 with long prompt, lyrics & safe area',
      (tester) async {
        tester.view.physicalSize = const Size(780, 1688);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        const longPrompt =
            'warm acoustic guitar with dusty tape vinyl crackle, brushed snare groove, late night intimate room ambience and gentle upright bass';
        const activeLyrics =
            '[Verse]\n窗外霓虹慢慢熄灭\n街道回到安静的蓝\n[Chorus]\n陪你再听完这一段旋律';

        await tester.pumpWidget(
          _wrap(
            mediaQuery: const MediaQueryData(
              size: Size(390, 844),
              padding: EdgeInsets.only(top: 44, bottom: 34),
            ),
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    currentTune: const MusicTuneConfig(
                      presetId: 'lofi_piano',
                      customCaption: longPrompt,
                      customLyrics: activeLyrics,
                      activeLyricId: 'draft_1',
                    ),
                    hooks: RadioComposerHooks(
                      onProbeRenderMode: (_, _) async {},
                    ),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        final stationeryRect = tester.getRect(
          find.byKey(const Key('radio_open_stationery_btn')),
        );
        final scrollRect = tester.getRect(
          find.descendant(
            of: find.byKey(const Key('radio_tune_sheet')),
            matching: find.byType(SingleChildScrollView),
          ).first,
        );
        final primaryBtnRect = tester.getRect(
          find.byKey(const Key('radio_tune_apply_btn')),
        );
        // BraunSheetScaffold footer has 12dp top padding below the top hairline divider.
        final footerDividerTop = primaryBtnRect.top - 12.0;

        expect(stationeryRect.bottom, lessThanOrEqualTo(scrollRect.bottom + 0.1));
        expect(stationeryRect.bottom, lessThanOrEqualTo(footerDividerTop + 0.1));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Screen 18: Composer has zero overflow at 320x568 @ 1.35x text scale',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1136);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _wrap(
            mediaQuery: const MediaQueryData(
              size: Size(320, 568),
              padding: EdgeInsets.only(top: 20, bottom: 34),
              textScaler: TextScaler.linear(1.35),
            ),
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    currentTune: const MusicTuneConfig(
                      presetId: 'lofi_piano',
                      customCaption:
                          'warm acoustic piano with gentle rain texture',
                      customLyrics: '[Verse]\n第一行歌词\n第二行歌词',
                    ),
                    hooks: RadioComposerHooks(
                      onProbeRenderMode: (_, _) async {},
                    ),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);
        expect(
          find.byKey(const Key('radio_open_stationery_btn')),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Screen 21: Radio archive header removes 48 kHz WAV and recent row uses unified chevron',
      (tester) async {
        await tester.pumpWidget(
          _wrap(
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioStationLibrarySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    favorites: const [],
                    recentTracks: const [
                      MusicCachedTrack(
                        id: 'c1',
                        title: '深夜钢琴',
                        presetId: 'lofi_piano',
                        caption: 'lofi piano',
                        bpm: 84,
                        seed: 101,
                        durationMs: 28000,
                        sizeBytes: 1024,
                        createdAtMs: 1000,
                      ),
                    ],
                    lyrics: LyricDraft.builtInSamples,
                    playingFavoriteId: null,
                    onPlayFavorite: (_) {},
                    onDeleteFavorite: (_) async => true,
                    onSelectLyric: (_) {},
                    onSwitchToInstrumental: () {},
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        expect(find.text('48 kHz WAV'), findsNothing);
        final toggle = find.byKey(const Key('radio_recent_cache_toggle'));
        expect(toggle, findsOneWidget);
        expect(
          find.descendant(of: toggle, matching: find.text('+')),
          findsNothing,
        );
        expect(
          find.descendant(of: toggle, matching: find.text('›')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'Screen 07: VoiceHeader eyebrow inherits app font without hardcoded monospace',
      (tester) async {
        await tester.pumpWidget(
          _wrap(
            Scaffold(
              body: VoiceHeader(
                palette: MorandiPalette.slateMist,
                voice: VoiceItem.placeholder,
                htpActive: true,
                compact: false,
                playing: false,
                amplitude: 0,
                modelLabel: 'VoxCPM2 · 中文',
                onSelect: () {},
                onSettings: () {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        final label = tester.widget<Text>(
          find.byKey(const Key('header_model_label')),
        );
        expect(label.style?.fontFamily, isNull);
        expect(
          label.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );
      },
    );

    testWidgets(
      'Screen 03: ModelSelectionPage onboarding uses 6-tooth PlayerSymbol.settings gear',
      (tester) async {
        final fake = FakeVoicePlatformBridge();
        await tester.pumpWidget(
          _wrap(
            Scaffold(
              body: ModelSelectionPage(
                bridge: fake,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8750',
                  chipNameEn: 'Snapdragon 8 Elite',
                  hexagonArch: 'v79',
                  chipSupportState: ChipSupportState.supported,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
                onOpenSettings: () {},
              ),
            ),
          ),
        );
        await tester.pump();
        final settingsBtn = find.byKey(const Key('system_settings_btn'));
        expect(settingsBtn, findsOneWidget);
        expect(find.byIcon(Icons.tune_rounded), findsNothing);
        final icon = tester.widget<PlayerIcon>(
          find.descendant(
            of: settingsBtn,
            matching: find.byType(PlayerIcon),
          ),
        );
        expect(icon.symbol, PlayerSymbol.settings);
      },
    );

    testWidgets(
      'Screen 12: BenchmarkRtfRuler ticks and real English tier labels stay non-overlapping at 320dp @ 1.35x',
      (tester) async {
        final en = AppStrings.forLocale(const Locale('en', 'US'));
        for (final labels in [
          (en.benchmarkTierSmooth, en.benchmarkTierMarginal, en.benchmarkTierSlow),
          ('Smooth', 'Borderline', 'Too slow'),
        ]) {
          await tester.pumpWidget(
            _wrap(
              mediaQuery: const MediaQueryData(
                size: Size(320, 568),
                textScaler: TextScaler.linear(1.35),
              ),
              Scaffold(
                body: SizedBox(
                  width: 276,
                  child: BenchmarkRtfRuler(
                    rtf: 0.85,
                    threshold: 0.8,
                    effectiveTier: BenchmarkTier.marginal,
                    smoothLabel: labels.$1,
                    marginalLabel: labels.$2,
                    slowLabel: labels.$3,
                    pinColor: MorandiPalette.slateMist.warning,
                    pal: MorandiPalette.slateMist,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          final t0 = tester.getRect(find.byKey(const Key('benchmark_tick_0')));
          final tThr = tester.getRect(
            find.byKey(const Key('benchmark_tick_threshold')),
          );
          final t10 = tester.getRect(find.byKey(const Key('benchmark_tick_1_0')));
          final t15 = tester.getRect(find.byKey(const Key('benchmark_tick_1_5')));
          expect(t0.right, lessThanOrEqualTo(tThr.left + 0.1));
          expect(tThr.right, lessThanOrEqualTo(t10.left + 0.1));
          expect(t10.right, lessThanOrEqualTo(t15.left + 0.1));
          // Verify no numeric tick clips vertically or horizontally.
          final rulerRect = tester.getRect(find.byType(BenchmarkRtfRuler));
          for (final tr in [t0, tThr, t10, t15]) {
            expect(tr.left, greaterThanOrEqualTo(rulerRect.left - 0.1));
            expect(tr.right, lessThanOrEqualTo(rulerRect.right + 0.1));
            expect(tr.bottom, lessThanOrEqualTo(rulerRect.bottom + 0.1));
          }
          for (final tk in const [
            Key('benchmark_tick_0'),
            Key('benchmark_tick_threshold'),
            Key('benchmark_tick_1_0'),
            Key('benchmark_tick_1_5'),
          ]) {
            expect(
              tester.renderObject<RenderParagraph>(find.byKey(tk)).didExceedMaxLines,
              isFalse,
            );
          }

          final smooth = tester.getRect(find.text(labels.$1));
          final marginal = tester.getRect(find.text(labels.$2));
          final slow = tester.getRect(find.text(labels.$3));
          expect(smooth.right, lessThanOrEqualTo(marginal.left + 0.01));
          expect(marginal.right, lessThanOrEqualTo(slow.left + 0.01));
          expect(tester.takeException(), isNull);
        }
      },
    );

    test(
      'Part B: MorandiPalette.fromSeed semantic tokens pass WCAG AA across full hue wheel',
      () {
        for (final isLight in [false, true]) {
          for (var hue = 0.0; hue < 360.0; hue += 30.0) {
            final pal = MorandiPalette.fromSeed(
              paletteIndex: 0,
              key: 'seed_${hue.round()}',
              name: 'seed',
              seedHue: hue,
              isLight: isLight,
            );
            for (final bg in [
              pal.surfaceTop,
              pal.surfaceMid,
              pal.surfaceBottom,
              pal.sheetBackground,
            ]) {
              expect(
                _contrastRatio(pal.danger, bg),
                greaterThanOrEqualTo(4.5),
                reason: 'danger isLight=$isLight hue=$hue bg=$bg',
              );
              expect(
                _contrastRatio(pal.warning, bg),
                greaterThanOrEqualTo(4.5),
                reason: 'warning isLight=$isLight hue=$hue bg=$bg',
              );
              expect(
                _contrastRatio(pal.success, bg),
                greaterThanOrEqualTo(4.5),
                reason: 'success isLight=$isLight hue=$hue bg=$bg',
              );
            }
          }
        }
        final mid = MorandiPalette.lerp(
          MorandiPalette.slateMist,
          MorandiPalette.dustyRose,
          0.5,
        );
        expect(mid.danger, MorandiPalette.slateMist.danger);
        expect(mid == MorandiPalette.slateMist, isFalse);
        expect(mid.hashCode, isNot(MorandiPalette.slateMist.hashCode));
      },
    );

    testWidgets('Part B: every modularized PlayerSymbol paints cleanly', (
      tester,
    ) async {
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(recorder);
      for (final symbol in PlayerSymbol.values) {
        await tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: PlayerIcon(symbol, color: Colors.white, size: 24),
          ),
        );
        final paintWidget = tester.widget<CustomPaint>(
          find.descendant(
            of: find.byType(PlayerIcon),
            matching: find.byType(CustomPaint),
          ),
        );
        paintWidget.painter!.paint(canvas, const Size(24, 24));
      }
      recorder.endRecording().dispose();
      expect(tester.takeException(), isNull);
    });
  });
}
