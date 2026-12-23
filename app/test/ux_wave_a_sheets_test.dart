import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/tts_reading/excerpt_editor_sheet.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/features/tts_reading/voice_list_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

VoiceItem _voice({
  required String id,
  required String name,
  bool custom = false,
  MorandiPalette? palette,
}) => VoiceItem(
  voiceId: id,
  rawDisplayName: name,
  title: name,
  genre: '',
  languageTag: 'en-US',
  previewText: '',
  palette: palette ?? MorandiPalette.dustyRose,
  style: VoiceStyle(
    prompt: custom ? 'Soft custom voice' : '',
    source: '',
    custom: custom,
  ),
);

String? _loadedFontFamily;

Future<void> _ensureProportionalFont() async {
  if (_loadedFontFamily != null) return;
  const candidates = <(String, String, String?)>[
    (
      'NotoSansCJK',
      '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
      '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    ),
    (
      'DejaVuSans',
      '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
      '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    ),
    (
      'LiberationSans',
      '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
      '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
    ),
  ];
  for (final (family, regularPath, boldPath) in candidates) {
    final regularFile = File(regularPath);
    if (!regularFile.existsSync()) continue;
    final loader = FontLoader(family);
    loader.addFont(
      Future.value(ByteData.sublistView(regularFile.readAsBytesSync())),
    );
    if (boldPath != null) {
      final boldFile = File(boldPath);
      if (boldFile.existsSync()) {
        loader.addFont(
          Future.value(ByteData.sublistView(boldFile.readAsBytesSync())),
        );
      }
    }
    await loader.load();
    _loadedFontFamily = family;
    return;
  }
}

Widget _host({
  required Locale locale,
  required Widget child,
  double textScale = 1.0,
}) => MaterialApp(
  locale: locale,
  theme: _loadedFontFamily == null
      ? null
      : ThemeData(fontFamily: _loadedFontFamily),
  builder: (context, inner) => MediaQuery(
    data: MediaQuery.of(context).copyWith(
      textScaler: TextScaler.linear(textScale),
      padding: const EdgeInsets.only(top: 24, bottom: 20),
    ),
    child: inner!,
  ),
  home: Scaffold(body: child),
);

void _expectWithinViewport(
  WidgetTester tester,
  Finder finder, {
  required double viewportWidth,
  required String label,
  bool checkNotTruncated = false,
}) {
  expect(finder, findsOneWidget, reason: '$label should be rendered');
  final rect = tester.getRect(finder);
  expect(rect.width, greaterThan(0), reason: '$label width collapsed');
  expect(rect.height, greaterThan(0), reason: '$label height collapsed');
  expect(
    rect.left,
    greaterThanOrEqualTo(-0.5),
    reason: '$label clipped on left ($rect)',
  );
  expect(
    rect.right,
    lessThanOrEqualTo(viewportWidth + 0.5),
    reason: '$label clipped on right ($rect > $viewportWidth)',
  );
  if (checkNotTruncated) {
    final paragraph = tester.renderObject<RenderParagraph>(finder);
    expect(
      paragraph.didExceedMaxLines,
      isFalse,
      reason: '$label was truncated with ellipsis',
    );
  }
}

bool _hasOpaquePixel(Uint8List rgba) {
  for (var i = 3; i < rgba.length; i += 4) {
    if (rgba[i] > 0) return true;
  }
  return false;
}

Future<Uint8List> _rasterizePainter(
  WidgetTester tester,
  CustomPainter painter, {
  int size = 24,
}) async {
  return (await tester.runAsync(() async {
    final recorder = ui.PictureRecorder();
    final canvas = ui.Canvas(recorder);
    painter.paint(canvas, ui.Size(size.toDouble(), size.toDouble()));
    final picture = recorder.endRecording();
    final image = await picture.toImage(size, size);
    final data = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
    picture.dispose();
    image.dispose();
    return data!.buffer.asUint8List();
  }))!;
}

void main() {
  setUpAll(_ensureProportionalFont);

  group('ExcerptEditorSheet v4 cardless hairline', () {
    testWidgets(
      'uses hairline input (no sheetCardBg), geometric check (no Icons.check_rounded), >=44dp targets, and submits custom text',
      (tester) async {
        SamplePassage? selected;
        final curated = SamplePassage.curatedForLanguage(languageCode: 'zh');

        await tester.pumpWidget(
          _host(
            locale: const Locale('zh', 'CN'),
            child: Builder(
              builder: (context) => TextButton(
                key: const Key('open'),
                onPressed: () => showExcerptEditorSheet(
                  context: context,
                  palette: MorandiPalette.dustyRose,
                  currentPassage: curated.first,
                  onSelectPassage: (p) => selected = p,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        // Zero legacy Material check icon.
        expect(find.byIcon(Icons.check_rounded), findsNothing);

        // Zero legacy sheetCardBg rounded big card around the text field.
        final cardContainers = tester.widgetList<Container>(find.byType(Container)).where((c) {
          final dec = c.decoration;
          return dec is BoxDecoration && dec.color == sheetCardBg;
        });
        expect(cardContainers, isEmpty);

        // Custom text input uses transparent hairline border with radius 10.
        final fieldContainer = tester
            .widgetList<Container>(
              find.ancestor(
                of: find.byKey(const Key('custom_audition_text_field')),
                matching: find.byType(Container),
              ),
            )
            .firstWhere((c) => c.decoration is BoxDecoration);
        final inputDec = fieldContainer.decoration! as BoxDecoration;
        expect(inputDec.color, Colors.transparent);
        expect(inputDec.borderRadius, BorderRadius.circular(10));
        expect(inputDec.border, isNotNull);

        // Selected curated passage renders active left bar + geometric check.
        expect(
          find.byKey(ValueKey('passage_active_bar_${curated.first.id}')),
          findsOneWidget,
        );
        expect(
          find.byKey(ValueKey('passage_check_${curated.first.id}')),
          findsOneWidget,
        );
        // Zero legacy RoundedRectangleBorder card rows with radius 14.
        final cardMaterials = tester.widgetList<Material>(find.byType(Material)).where(
          (m) => m.borderRadius == BorderRadius.circular(14),
        );
        expect(cardMaterials, isEmpty);

        // Touch targets >= 44dp (submit button) and >= 48dp (curated rows).
        final submitFinder = find.byKey(const Key('audition_custom_text_btn'));
        expect(tester.getSize(submitFinder).height, greaterThanOrEqualTo(44));
        for (final passage in curated) {
          final rowFinder = find.ancestor(
            of: find.text(passage.title),
            matching: find.byType(InkWell),
          ).first;
          expect(tester.getSize(rowFinder).height, greaterThanOrEqualTo(48));
        }

        // Hairline dividers separate curated rows.
        expect(find.byType(Divider), findsNWidgets(curated.length + 1));

        // Submit custom text works and closes sheet.
        await tester.enterText(
          find.byKey(const Key('custom_audition_text_field')),
          '这是一段 v4 细线试听文本。',
        );
        await tester.tap(submitFinder);
        await tester.pumpAndSettle();
        expect(selected, isNotNull);
        expect(selected!.isCustom, isTrue);
        expect(selected!.fullText, '这是一段 v4 细线试听文本。');
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'has zero overflow at 320dp @ 1.35x across EN / ZH / ES locales',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1280);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        for (final locale in const [
          Locale('en', 'US'),
          Locale('zh', 'CN'),
          Locale('es', 'ES'),
        ]) {
          final curated = SamplePassage.curatedForLanguage(
            languageCode: locale.languageCode,
          );
          final langCtrl = AppLanguageController(
            switch (locale.languageCode) {
              'zh' => AppLanguage.zh,
              'es' => AppLanguage.es,
              _ => AppLanguage.en,
            },
          );
          await tester.pumpWidget(
            _host(
              locale: locale,
              textScale: 1.35,
              child: Builder(
                builder: (context) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showExcerptEditorSheet(
                    context: context,
                    palette: MorandiPalette.dustyRose,
                    currentPassage: curated.first,
                    onSelectPassage: (_) {},
                    languageController: langCtrl,
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open')));
          await tester.pumpAndSettle();

          final strings = AppStrings.forLocale(locale);
          final submitBtn = find.byKey(const Key('audition_custom_text_btn'));
          expect(
            tester.getSize(submitBtn).height,
            greaterThanOrEqualTo(44),
            reason: 'Submit target too small for ${locale.languageCode}',
          );
          _expectWithinViewport(
            tester,
            find.text(strings.excerptSheetTitle),
            viewportWidth: 320,
            label: 'excerptSheetTitle (${locale.languageCode})',
            checkNotTruncated: true,
          );
          _expectWithinViewport(
            tester,
            submitBtn,
            viewportWidth: 320,
            label: 'audition_custom_text_btn (${locale.languageCode})',
          );
          _expectWithinViewport(
            tester,
            find.text(strings.excerptPreviewAction),
            viewportWidth: 320,
            label: 'excerptPreviewAction (${locale.languageCode})',
            checkNotTruncated: true,
          );
          _expectWithinViewport(
            tester,
            find.text(strings.curatedPassagesTitle),
            viewportWidth: 320,
            label: 'curatedPassagesTitle (${locale.languageCode})',
            checkNotTruncated: true,
          );
          _expectWithinViewport(
            tester,
            find.text(curated.first.title),
            viewportWidth: 320,
            label: 'firstPassageTitle (${locale.languageCode})',
            checkNotTruncated: true,
          );
          expect(
            tester.takeException(),
            isNull,
            reason: 'Overflow in ExcerptEditorSheet for ${locale.languageCode}',
          );

          Navigator.of(tester.element(find.byKey(const Key('custom_audition_text_field')))).pop();
          await tester.pumpAndSettle();
        }
      },
    );
  });

  group('VoiceListSheet v4 cardless hairline', () {
    testWidgets(
      'uses PlayerSymbol.add, 1.5px geometric glyphs, zero legacy Material icons, and active bar across phases',
      (tester) async {
        final voices = [
          _voice(
            id: 'custom_1',
            name: 'Night Reader',
            custom: true,
            palette: MorandiPalette.dustyRose,
          ),
          _voice(
            id: 'natural',
            name: 'Natural',
            palette: MorandiPalette.sageAsh,
          ),
          _voice(
            id: 'calm',
            name: 'Calm',
            palette: MorandiPalette.slateMist,
          ),
        ];
        final playback = ValueNotifier<VoicePlayback>((
          voice: voices[0],
          phase: PreviewPhase.ready,
          amplitude: 0,
        ));
        addTearDown(playback.dispose);

        await tester.pumpWidget(
          _host(
            locale: const Locale('en', 'US'),
            child: Builder(
              builder: (context) => TextButton(
                key: const Key('open'),
                onPressed: () => showVoiceListSheet(
                  context: context,
                  voices: voices,
                  playback: playback,
                  onTap: (_) {},
                  onCreate: () {},
                  onManage: (_) {},
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        // Zero legacy chunky Material icons.
        expect(find.byIcon(Icons.add_rounded), findsNothing);
        expect(find.byIcon(Icons.more_horiz_rounded), findsNothing);
        expect(find.byIcon(Icons.play_arrow_rounded), findsNothing);
        expect(find.byIcon(Icons.stop_rounded), findsNothing);
        expect(find.byIcon(Icons.refresh_rounded), findsNothing);

        // create_role uses PlayerIcon(PlayerSymbol.add) with >=44dp height.
        final createBtn = find.byKey(const Key('create_role'));
        expect(
          find.descendant(
            of: createBtn,
            matching: find.byWidgetPredicate(
              (w) => w is PlayerIcon && w.symbol == PlayerSymbol.add,
            ),
          ),
          findsOneWidget,
        );
        expect(tester.getSize(createBtn).height, greaterThanOrEqualTo(44));

        // Zero legacy 18px rounded card rows.
        for (final voice in voices) {
          final mat = tester.widget<Material>(
            find.byKey(ValueKey('voice_row_${voice.voiceId}')),
          );
          expect(mat.borderRadius, isNull);
        }

        // Active bar appears only on selected row.
        expect(
          find.byKey(const ValueKey('voice_active_bar_custom_1')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey('voice_active_bar_natural')),
          findsNothing,
        );

        // Hairline dividers: 1 per section header + 1 after each row.
        expect(find.byType(Divider), findsNWidgets(2 + voices.length));

        // Right-aligned glyph X axis matches between custom and built-in rows.
        final customGlyph = find.byKey(const ValueKey('voice_row_symbol_custom_1'));
        final builtinGlyph = find.byKey(const ValueKey('voice_row_symbol_natural'));
        expect(
          tester.getCenter(customGlyph).dx,
          closeTo(tester.getCenter(builtinGlyph).dx, 0.5),
        );

        final semanticsHandle = tester.ensureSemantics();
        try {
          final strings = AppStrings.forLocale(const Locale('en', 'US'));

          // Actual InkWell / IconButton hit-target sizes on rows with and without manage action.
          for (final voice in voices) {
            final rowFinder = find.byKey(ValueKey('voice_row_${voice.voiceId}'));
            final inkWells = find.descendant(
              of: rowFinder,
              matching: find.byType(InkWell),
            );
            final expectedInkWellCount = voice.voiceId == 'custom_1' ? 3 : 1;
            expect(
              inkWells,
              findsNWidgets(expectedInkWellCount),
              reason:
                  'voice_row_${voice.voiceId} expected $expectedInkWellCount InkWell target(s) (includes IconButton internal InkWell)',
            );
            for (var i = 0; i < expectedInkWellCount; i++) {
              final hitSize = tester.getSize(inkWells.at(i));
              expect(
                hitSize.width,
                greaterThanOrEqualTo(44.0),
                reason: 'voice_row_${voice.voiceId} InkWell[$i] width < 44dp',
              );
              expect(
                hitSize.height,
                greaterThanOrEqualTo(56.0),
                reason: 'voice_row_${voice.voiceId} InkWell[$i] height < 56dp',
              );
            }
          }

          // Manage IconButton target >= 44x44 (spec: 48x56).
          final manageBtnFinder = find.byKey(const ValueKey('manage_custom_1'));
          expect(tester.widget(manageBtnFinder), isA<IconButton>());
          final manageSize = tester.getSize(manageBtnFinder);
          expect(manageSize.width, greaterThanOrEqualTo(48));
          expect(manageSize.height, greaterThanOrEqualTo(56));

          // Verify all 5 PreviewPhase states: distinct rendered vector glyphs + semantics hints.
          final glyphFinder = find.byKey(
            const ValueKey('voice_row_symbol_custom_1'),
          );
          final customRowTapSemantics = find.descendant(
            of: find.byKey(const ValueKey('voice_row_custom_1')),
            matching: find.byWidgetPredicate(
              (w) => w is Semantics && w.properties.button == true,
            ),
          );

          final renderedByPhase = <PreviewPhase, Uint8List>{};
          final expectedHints = <PreviewPhase, String>{
            PreviewPhase.ready: strings.voiceRowPlayHint,
            PreviewPhase.queued: strings.cancelPreviewLabel,
            PreviewPhase.generating: strings.cancelPreviewLabel,
            PreviewPhase.failed: strings.retry,
            PreviewPhase.playing: strings.voiceRowPauseHint,
          };

          for (final phase in const [
            PreviewPhase.ready,
            PreviewPhase.queued,
            PreviewPhase.generating,
            PreviewPhase.failed,
            PreviewPhase.playing,
          ]) {
            playback.value = (
              voice: voices[0],
              phase: phase,
              amplitude: phase == PreviewPhase.playing ? 0.6 : 0,
            );
            await tester.pump();
            await tester.pump(const Duration(milliseconds: 120));
            expect(glyphFinder, findsOneWidget);

            // Assert semantics hint matches phase.
            final semanticsWidget = tester.widget<Semantics>(
              customRowTapSemantics.first,
            );
            expect(
              semanticsWidget.properties.hint,
              expectedHints[phase],
              reason: 'Semantics hint mismatch for $phase',
            );
            final node = tester.getSemantics(customRowTapSemantics.first);
            expect(
              node.hint,
              expectedHints[phase],
              reason: 'Resolved SemanticsNode hint mismatch for $phase',
            );

            // Retry subtitle appears exclusively on PreviewPhase.failed.
            expect(
              find.descendant(
                of: find.byKey(const ValueKey('voice_row_custom_1')),
                matching: find.text(strings.retry),
              ),
              phase == PreviewPhase.failed ? findsOneWidget : findsNothing,
              reason: 'Retry label visibility mismatch for $phase',
            );

            if (phase == PreviewPhase.playing) {
              expect(
                find.descendant(
                  of: glyphFinder,
                  matching: find.byWidgetPredicate(
                    (w) => w is PlayerIcon && w.symbol == PlayerSymbol.waveform,
                  ),
                ),
                findsOneWidget,
              );
              final paint = tester.widget<CustomPaint>(
                find.descendant(
                  of: glyphFinder,
                  matching: find.byType(CustomPaint),
                ).first,
              );
              expect(paint.painter, isNotNull);
              renderedByPhase[phase] = await _rasterizePainter(
                tester,
                paint.painter!,
              );
            } else {
              final paint = tester.widget<CustomPaint>(
                find.descendant(
                  of: glyphFinder,
                  matching: find.byType(CustomPaint),
                ).first,
              );
              expect(paint.painter, isNotNull);
              expect(
                paint.painter.runtimeType.toString(),
                '_VoiceRowStateGlyphPainter',
              );
              renderedByPhase[phase] = await _rasterizePainter(
                tester,
                paint.painter!,
              );
            }
            expect(tester.takeException(), isNull);
          }

          // Every glyph (including playing waveform) must draw non-blank pixels before pairwise comparison.
          for (final phase in const [
            PreviewPhase.ready,
            PreviewPhase.queued,
            PreviewPhase.generating,
            PreviewPhase.failed,
            PreviewPhase.playing,
          ]) {
            expect(
              _hasOpaquePixel(renderedByPhase[phase]!),
              isTrue,
              reason: '$phase glyph rendered blank pixels',
            );
          }

          // Play (ready), Stop (queued/generating), Retry (failed), and Waveform (playing) produce distinct glyphs.
          expect(
            renderedByPhase[PreviewPhase.queued],
            equals(renderedByPhase[PreviewPhase.generating]),
            reason: 'queued and generating must share the stop glyph',
          );
          expect(
            renderedByPhase[PreviewPhase.ready],
            isNot(equals(renderedByPhase[PreviewPhase.queued])),
            reason: 'ready play glyph must differ from stop glyph',
          );
          expect(
            renderedByPhase[PreviewPhase.failed],
            isNot(equals(renderedByPhase[PreviewPhase.ready])),
            reason: 'failed retry glyph must differ from play glyph',
          );
          expect(
            renderedByPhase[PreviewPhase.failed],
            isNot(equals(renderedByPhase[PreviewPhase.queued])),
            reason: 'failed retry glyph must differ from stop glyph',
          );
          expect(
            renderedByPhase[PreviewPhase.playing],
            isNot(equals(renderedByPhase[PreviewPhase.ready])),
            reason: 'playing waveform glyph must differ from play glyph',
          );
          expect(
            renderedByPhase[PreviewPhase.playing],
            isNot(equals(renderedByPhase[PreviewPhase.queued])),
            reason: 'playing waveform glyph must differ from stop glyph',
          );
          expect(
            renderedByPhase[PreviewPhase.playing],
            isNot(equals(renderedByPhase[PreviewPhase.failed])),
            reason: 'playing waveform glyph must differ from retry glyph',
          );
        } finally {
          semanticsHandle.dispose();
        }
      },
    );

    testWidgets(
      'has zero overflow at 320dp @ 1.35x across EN / ZH / ES locales with custom manage action',
      (tester) async {
        final hasProportionalFont = _loadedFontFamily != null;
        tester.view.physicalSize = const Size(640, 1280);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final voices = [
          _voice(
            id: 'custom_long',
            name: 'Voz personalizada muy larga de lectura nocturna',
            custom: true,
            palette: MorandiPalette.dustyRose,
          ),
          _voice(
            id: 'natural',
            name: 'Natural',
            palette: MorandiPalette.sageAsh,
          ),
        ];

        for (final locale in const [
          Locale('en', 'US'),
          Locale('zh', 'CN'),
          Locale('es', 'ES'),
        ]) {
          final langCtrl = AppLanguageController(
            switch (locale.languageCode) {
              'zh' => AppLanguage.zh,
              'es' => AppLanguage.es,
              _ => AppLanguage.en,
            },
          );
          final playback = ValueNotifier<VoicePlayback>((
            voice: voices.first,
            phase: PreviewPhase.failed,
            amplitude: 0,
          ));
          addTearDown(playback.dispose);

          await tester.pumpWidget(
            _host(
              locale: locale,
              textScale: 1.35,
              child: Builder(
                builder: (context) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showVoiceListSheet(
                    context: context,
                    voices: voices,
                    playback: playback,
                    onTap: (_) {},
                    onCreate: () {},
                    onManage: (_) {},
                    languageController: langCtrl,
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open')));
          await tester.pumpAndSettle();

          final strings = AppStrings.forLocale(locale);
          final createBtn = find.byKey(const Key('create_role'));
          final manageBtn = find.byKey(const ValueKey('manage_custom_long'));
          final customRow = find.byKey(const ValueKey('voice_row_custom_long'));
          final builtinRow = find.byKey(const ValueKey('voice_row_natural'));

          expect(tester.getSize(createBtn).height, greaterThanOrEqualTo(44));
          final customInkWells = find.descendant(
            of: customRow,
            matching: find.byType(InkWell),
          );
          final builtinInkWells = find.descendant(
            of: builtinRow,
            matching: find.byType(InkWell),
          );
          expect(customInkWells, findsNWidgets(3));
          expect(builtinInkWells, findsOneWidget);
          for (var i = 0; i < 3; i++) {
            expect(tester.getSize(customInkWells.at(i)).width, greaterThanOrEqualTo(44));
            expect(tester.getSize(customInkWells.at(i)).height, greaterThanOrEqualTo(56));
          }
          expect(tester.getSize(builtinInkWells).width, greaterThanOrEqualTo(44));
          expect(tester.getSize(builtinInkWells).height, greaterThanOrEqualTo(56));
          expect(tester.widget(manageBtn), isA<IconButton>());
          expect(tester.getSize(manageBtn).width, greaterThanOrEqualTo(44));
          expect(tester.getSize(manageBtn).height, greaterThanOrEqualTo(44));

          _expectWithinViewport(
            tester,
            find.text(strings.selectRoleTitle),
            viewportWidth: 320,
            label: 'selectRoleTitle (${locale.languageCode})',
            checkNotTruncated: true,
          );
          _expectWithinViewport(
            tester,
            createBtn,
            viewportWidth: 320,
            label: 'create_role (${locale.languageCode})',
          );
          _expectWithinViewport(
            tester,
            find.text(strings.createRoleAction),
            viewportWidth: 320,
            label: 'createRoleAction (${locale.languageCode})',
            checkNotTruncated: true,
          );
          _expectWithinViewport(
            tester,
            find.text(strings.myRolesSection),
            viewportWidth: 320,
            label: 'myRolesSection (${locale.languageCode})',
            checkNotTruncated: true,
          );
          // When proportional fonts are unavailable (bare runner using 1.0em
          // square Ahem glyphs), ES 'Estilos integrados' / 'Reintentar' exceed
          // narrow 320dp widths purely due to monospace test metrics.
          _expectWithinViewport(
            tester,
            find.text(strings.builtinStylesSection),
            viewportWidth: 320,
            label: 'builtinStylesSection (${locale.languageCode})',
            checkNotTruncated: hasProportionalFont || locale.languageCode != 'es',
          );
          _expectWithinViewport(
            tester,
            find.text(voices.first.title),
            viewportWidth: 320,
            label: 'customVoiceTitle (${locale.languageCode})',
          );
          _expectWithinViewport(
            tester,
            find.text(strings.retry),
            viewportWidth: 320,
            label: 'retrySubtitle (${locale.languageCode})',
            checkNotTruncated: hasProportionalFont || locale.languageCode != 'es',
          );
          _expectWithinViewport(
            tester,
            find.text(voices.last.title),
            viewportWidth: 320,
            label: 'builtinVoiceTitle (${locale.languageCode})',
            checkNotTruncated: true,
          );
          _expectWithinViewport(
            tester,
            manageBtn,
            viewportWidth: 320,
            label: 'manage_custom_long (${locale.languageCode})',
          );
          expect(
            tester.takeException(),
            isNull,
            reason: 'Overflow in VoiceListSheet for ${locale.languageCode}',
          );

          Navigator.of(tester.element(find.byKey(const Key('create_role')))).pop();
          await tester.pumpAndSettle();
        }
      },
    );
  });
}
