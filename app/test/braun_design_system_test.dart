import 'dart:async';
import 'dart:io';

import 'package:bellbird/core/design/braun_crystal_progress_bar.dart';
import 'package:bellbird/core/design/braun_linear_scale.dart';
import 'package:bellbird/core/design/braun_primitives.dart';
import 'package:bellbird/core/design/braun_script_stage.dart';
import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/features/voice_studio/role_trim.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

double _contrastRatio(Color a, Color b) {
  final la = a.computeLuminance();
  final lb = b.computeLuminance();
  final hi = la > lb ? la : lb;
  final lo = la > lb ? lb : la;
  return (hi + 0.05) / (lo + 0.05);
}

Color _compositeOver(Color fg, Color bg) => Color.alphaBlend(fg, bg);

void _expectColorClose(Color actual, Color expected, {String? reason}) {
  final da = ((actual.a - expected.a) * 255).abs();
  final dr = ((actual.r - expected.r) * 255).abs();
  final dg = ((actual.g - expected.g) * 255).abs();
  final db = ((actual.b - expected.b) * 255).abs();
  expect(
    da <= 1.0 && dr <= 1.0 && dg <= 1.0 && db <= 1.0,
    isTrue,
    reason:
        '${reason ?? 'color mismatch'}: actual=$actual expected=$expected '
        '(diff ARGB=($da, $dr, $dg, $db))',
  );
}

Widget _wrap(
  Widget child, {
  Size size = const Size(390, 844),
  EdgeInsets padding = EdgeInsets.zero,
}) {
  return MaterialApp(
    home: MediaQuery(
      data: MediaQueryData(
        size: size,
        padding: padding,
        disableAnimations: true,
      ),
      child: Scaffold(body: child),
    ),
  );
}

void main() {
  group('OKLCH & MorandiPalette registries', () {
    test('oklchToColor handles extremes, arbitrary hues, and huge chroma', () {
      final black = oklchToColor(0.0, 0.0, 0.0);
      final white = oklchToColor(1.0, 0.0, 120.0);
      expect(black.computeLuminance(), lessThan(0.001));
      expect(white.computeLuminance(), greaterThan(0.99));

      // Negative and >360 hues match wrapped angle.
      expect(
        oklchToColor(0.6, 0.1, -25.0),
        equals(oklchToColor(0.6, 0.1, 335.0)),
      );
      expect(
        oklchToColor(0.6, 0.1, 410.0),
        equals(oklchToColor(0.6, 0.1, 50.0)),
      );

      // Extremely large chroma stays saturated (clamped upper bound 0.5) rather
      // than collapsing to gray #808080 after 14 bisection steps.
      final extremeBlue = oklchToColor(0.6, 10000.0, 235.0);
      expect(extremeBlue.a, equals(1.0));
      expect(extremeBlue.b, greaterThan(extremeBlue.r + 0.18));
      expect(extremeBlue, isNot(equals(const Color(0xFF808080))));

      // Non-finite inputs are guarded.
      expect(
        oklchToColor(double.nan, double.nan, double.infinity).a,
        equals(1.0),
      );
    });

    test(
      'single allPalettes/orderedFallbacks table (0..7) matches MorandiPalette.fromSeed within 1/255',
      () {
        const specs = [
          (0, 'dusty_rose', '暮玫瑰', 14.0, false, 1.05),
          (1, 'slate_mist', '雾海蓝', 235.0, false, 1.00),
          (2, 'sage_ash', '松石绿', 168.0, false, 1.00),
          (3, 'oat_khaki', '暖檀褐', 78.0, true, 1.00),
          (4, 'lilac_smoke', '暮烟紫', 295.0, false, 1.00),
          (5, 'terracotta', '焦糖陶土', 46.0, false, 1.05),
          (6, 'celadon_porcelain', '陶瓷青白', 200.0, true, 0.72),
          (7, 'indigo_ink', '黛青墨', 260.0, false, 0.90),
        ];

        expect(MorandiPalette.allPalettes, hasLength(8));
        expect(MorandiPalette.orderedFallbacks, same(MorandiPalette.allPalettes));

        for (final (idx, key, name, hue, isLight, cMul) in specs) {
          final actual = MorandiPalette.allPalettes[idx];
          final derived = MorandiPalette.fromSeed(
            paletteIndex: idx,
            key: key,
            name: name,
            seedHue: hue,
            isLight: isLight,
            chromaMul: cMul,
          );
          expect(actual.paletteIndex, equals(idx));
          expect(actual.key, equals(key));
          expect(actual.name, equals(name));
          expect(actual.seedHue, equals(hue));
          expect(actual.isLight, equals(isLight));
          expect(MorandiPalette.byIndex(idx), same(actual));
          expect(MorandiPalette.byKey(key), same(actual));

          _expectColorClose(actual.surfaceTop, derived.surfaceTop, reason: '$key.surfaceTop');
          _expectColorClose(actual.surfaceMid, derived.surfaceMid, reason: '$key.surfaceMid');
          _expectColorClose(actual.surfaceBottom, derived.surfaceBottom, reason: '$key.surfaceBottom');
          _expectColorClose(actual.sheetBackground, derived.sheetBackground, reason: '$key.sheetBackground');
          _expectColorClose(actual.accent, derived.accent, reason: '$key.accent');
          _expectColorClose(actual.ink, derived.ink, reason: '$key.ink');
          _expectColorClose(actual.inkSecondary, derived.inkSecondary, reason: '$key.inkSecondary');
          _expectColorClose(actual.hairline, derived.hairline, reason: '$key.hairline');
          _expectColorClose(actual.iconMuted, derived.iconMuted, reason: '$key.iconMuted');
          _expectColorClose(actual.ctaFill, derived.ctaFill, reason: '$key.ctaFill');
          _expectColorClose(actual.ctaInk, derived.ctaInk, reason: '$key.ctaInk');
          _expectColorClose(actual.dialBedTop, derived.dialBedTop, reason: '$key.dialBedTop');
          _expectColorClose(actual.dialBedMid, derived.dialBedMid, reason: '$key.dialBedMid');
          _expectColorClose(actual.dialBedBot, derived.dialBedBot, reason: '$key.dialBedBot');
          _expectColorClose(actual.dialInk, derived.dialInk, reason: '$key.dialInk');
          _expectColorClose(actual.dialNeedle, derived.dialNeedle, reason: '$key.dialNeedle');
          _expectColorClose(actual.dispCool, derived.dispCool, reason: '$key.dispCool');
          _expectColorClose(actual.dispWarm, derived.dispWarm, reason: '$key.dispWarm');
          _expectColorClose(actual.shadowColor, derived.shadowColor, reason: '$key.shadowColor');
          _expectColorClose(actual.seamDark, derived.seamDark, reason: '$key.seamDark');
          _expectColorClose(actual.seamLight, derived.seamLight, reason: '$key.seamLight');
          _expectColorClose(actual.danger, derived.danger, reason: '$key.danger');
          _expectColorClose(actual.warning, derived.warning, reason: '$key.warning');
          _expectColorClose(actual.success, derived.success, reason: '$key.success');
        }

        // Index 3 is the sole classic Braun T3 light aluminum oatKhaki.
        expect(MorandiPalette.allPalettes[3], same(MorandiPalette.oatKhaki));
        expect(MorandiPalette.oatKhaki.isLight, isTrue);
        expect(MorandiPalette.byKey('oat_khaki'), same(MorandiPalette.oatKhaki));
        expect(MorandiPalette.byKey('oat_aluminum'), same(MorandiPalette.oatKhaki));
        expect(MorandiPalette.forVoiceId('fast_crisp'), same(MorandiPalette.oatKhaki));
        expect(MorandiPalette.defaultSurface, same(MorandiPalette.slateMist));

        // Safe modulo indexing for negative & out-of-range indices.
        expect(MorandiPalette.byIndex(-1), same(MorandiPalette.slateMist));
        expect(MorandiPalette.byIndex(99), same(MorandiPalette.oatKhaki));
        expect(MorandiPalette.byKey('nonexistent'), isNull);
      },
    );

    test(
      'all 8 palettes pass WCAG AA (>= 4.5:1) including editorGradient & composited context text',
      () {
        for (final pal in MorandiPalette.allPalettes) {
          expect(_contrastRatio(pal.ink, pal.surfaceMid), greaterThanOrEqualTo(4.5));
          expect(_contrastRatio(pal.ctaInk, pal.ctaFill), greaterThanOrEqualTo(4.5));
          expect(_contrastRatio(pal.ink, pal.sheetBackground), greaterThanOrEqualTo(4.5));
          expect(_contrastRatio(pal.accent, pal.surfaceMid), greaterThanOrEqualTo(4.5));
          expect(_contrastRatio(pal.iconMuted, pal.surfaceMid), greaterThanOrEqualTo(4.5));
          expect(_contrastRatio(pal.iconMuted, pal.sheetBackground), greaterThanOrEqualTo(4.5));
          for (final stop in pal.editorGradient.colors) {
            expect(
              _contrastRatio(pal.inkSecondary, stop),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} inkSecondary over editorGradient stop $stop',
            );
          }

          // Semantic status tokens (danger / warning / success) clear WCAG AA
          // on every surface stop and sheet background across all 8 palettes.
          for (final bg in [
            pal.surfaceTop,
            pal.surfaceMid,
            pal.surfaceBottom,
            pal.sheetBackground,
          ]) {
            expect(
              _contrastRatio(pal.danger, bg),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} danger over $bg',
            );
            expect(
              _contrastRatio(pal.warning, bg),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} warning over $bg',
            );
            expect(
              _contrastRatio(pal.success, bg),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} success over $bg',
            );
          }

          // Alpha-composited BraunScriptStage context lines over all surface stops.
          for (final bg in [pal.surfaceTop, pal.surfaceMid, pal.surfaceBottom]) {
            for (final alpha in [0.78, 0.76, 0.72]) {
              final composited = _compositeOver(pal.ink.withValues(alpha: alpha), bg);
              expect(
                _contrastRatio(composited, bg),
                greaterThanOrEqualTo(4.5),
                reason: '${pal.key} alpha=$alpha over $bg',
              );
            }
          }
        }
      },
    );

    test('lerp interpolates same-polarity smoothly and avoids gray collapse cross-polarity', () {
      final d1 = MorandiPalette.slateMist;
      final d2 = MorandiPalette.dustyRose;
      final sameMid = MorandiPalette.lerp(d1, d2, 0.5);
      expect(sameMid.surfaceMid, equals(Color.lerp(d1.surfaceMid, d2.surfaceMid, 0.5)));
      expect(sameMid.sheetBackground, equals(Color.lerp(d1.sheetBackground, d2.sheetBackground, 0.5)));
      expect(sameMid.ctaFill, equals(Color.lerp(d1.ctaFill, d2.ctaFill, 0.5)));
      expect(sameMid.dialBedMid, equals(Color.lerp(d1.dialBedMid, d2.dialBedMid, 0.5)));
      expect(sameMid.dispCool, equals(Color.lerp(d1.dispCool, d2.dispCool, 0.5)));
      expect(sameMid.dispWarm, equals(Color.lerp(d1.dispWarm, d2.dispWarm, 0.5)));

      // Cross-polarity dark <-> light switches cleanly without muddy mid-gray.
      final dark = MorandiPalette.slateMist;
      final light = MorandiPalette.oatKhaki;
      final before = MorandiPalette.lerp(dark, light, 0.49);
      final after = MorandiPalette.lerp(dark, light, 0.50);
      expect(before, equals(dark));
      expect(after, equals(light));
      expect(_contrastRatio(before.ink, before.surfaceMid), greaterThanOrEqualTo(4.5));
      expect(_contrastRatio(after.ink, after.surfaceMid), greaterThanOrEqualTo(4.5));
    });
  });

  group('BraunPrimitives', () {
    testWidgets('BraunPrimaryButton enforces 48dp height, busy/disabled, and no-underline link', (tester) async {
      var primaryTaps = 0;
      var secondaryTaps = 0;

      await tester.pumpWidget(
        _wrap(
          BraunPrimaryButton(
            palette: MorandiPalette.slateMist,
            label: '保存并唱',
            buttonKey: const Key('primary'),
            secondaryLinkLabel: '仅存词稿 ›',
            secondaryLinkKey: const Key('secondary'),
            onPressed: () => primaryTaps++,
            onSecondaryLink: () => secondaryTaps++,
          ),
        ),
      );

      expect(tester.getSize(find.byKey(const Key('primary'))).height, equals(48.0));
      final linkText = tester.widget<Text>(find.text('仅存词稿 ›'));
      expect(linkText.style?.decoration, equals(TextDecoration.none));

      await tester.tap(find.byKey(const Key('primary')));
      await tester.tap(find.byKey(const Key('secondary')));
      expect(primaryTaps, equals(1));
      expect(secondaryTaps, equals(1));

      await tester.pumpWidget(
        _wrap(
          BraunPrimaryButton(
            palette: MorandiPalette.oatKhaki,
            label: '保存并唱',
            busy: true,
            buttonKey: const Key('primary'),
            onPressed: () => primaryTaps++,
          ),
        ),
      );
      expect(find.text('保存并唱…'), findsOneWidget);
      await tester.tap(find.byKey(const Key('primary')));
      expect(primaryTaps, equals(1));
    });

    testWidgets('BraunEtchedRow enforces accent semantics, hugs right edge at 300dp, and avoids 180dp overflow', (tester) async {
      const pal = MorandiPalette.slateMist;
      await tester.pumpWidget(
        _wrap(
          Column(
            children: [
              SizedBox(
                width: 300,
                child: BraunEtchedRow(
                  key: const Key('row_300'),
                  palette: pal,
                  title: '温润男声',
                  subtitle: '内置 · 舒缓自然',
                  leadingDotColor: pal.accent,
                  trailingText: '当前',
                  trailingKey: const Key('active_trailing'),
                  isActiveState: true,
                  onTap: () {},
                ),
              ),
              BraunEtchedRow(
                palette: pal,
                title: '性能试测',
                trailingText: '测速',
                trailingKey: const Key('nav_trailing'),
                isActiveState: false,
                showChevron: true,
                onTap: () {},
              ),
              SizedBox(
                width: 180,
                child: BraunEtchedRow(
                  key: const Key('row_180'),
                  palette: MorandiPalette.oatKhaki,
                  title: '非常长的电台名称不能溢出屏幕',
                  trailingText: '非常长的状态说明文字',
                  trailingKey: const Key('narrow_trailing'),
                  showChevron: true,
                  onTap: () {},
                ),
              ),
            ],
          ),
        ),
      );

      expect(tester.takeException(), isNull);
      expect(tester.widget<Text>(find.byKey(const Key('active_trailing'))).style?.color, equals(pal.accent));
      expect(tester.widget<Text>(find.byKey(const Key('nav_trailing'))).style?.color, equals(pal.iconMuted));
      expect(find.text('›'), findsNWidgets(2));

      final row300Rect = tester.getRect(find.byKey(const Key('row_300')));
      final activeRect = tester.getRect(find.byKey(const Key('active_trailing')));
      expect((row300Rect.right - activeRect.right).abs(), lessThanOrEqualTo(1.0));

      final row180Rect = tester.getRect(find.byKey(const Key('row_180')));
      final narrowRect = tester.getRect(find.byKey(const Key('narrow_trailing')));
      expect(narrowRect.right, lessThanOrEqualTo(row180Rect.right + 0.5));
    });

    testWidgets('BraunEtchedField hint uses opaque iconMuted; section label & detent bar interact', (tester) async {
      var sectionActionTapped = 0;
      String? selectedDetent = 'cn';
      final controller = TextEditingController();
      final focusNode = FocusNode();
      addTearDown(controller.dispose);
      addTearDown(focusNode.dispose);

      await tester.pumpWidget(
        _wrap(
          StatefulBuilder(
            builder: (context, setState) {
              return Column(
                children: [
                  BraunSectionLabel(
                    palette: MorandiPalette.oatKhaki,
                    label: '电台频率',
                    trailingActionLabel: '+ 新建 ›',
                    trailingKey: const Key('section_action'),
                    onTrailingAction: () => sectionActionTapped++,
                  ),
                  BraunEtchedField(
                    palette: MorandiPalette.oatKhaki,
                    label: '标题',
                    hintText: '输入标题',
                    controller: controller,
                    focusNode: focusNode,
                    showLeadingBar: true,
                    fieldKey: const Key('etched_field'),
                  ),
                  BraunDetentBar<String>(
                    palette: MorandiPalette.oatKhaki,
                    selected: selectedDetent!,
                    options: const [
                      BraunDetentOption(value: 'cn', label: '国内源', key: Key('det_cn')),
                      BraunDetentOption(value: 'intl', label: '国际源', key: Key('det_intl')),
                    ],
                    onChanged: (v) => setState(() => selectedDetent = v),
                  ),
                ],
              );
            },
          ),
        ),
      );

      final tf = tester.widget<TextField>(find.byType(TextField));
      expect(tf.decoration?.hintStyle?.color, equals(MorandiPalette.oatKhaki.iconMuted));
      expect(
        _contrastRatio(
          tf.decoration!.hintStyle!.color!,
          MorandiPalette.oatKhaki.sheetBackground,
        ),
        greaterThanOrEqualTo(4.5),
      );

      await tester.tap(find.byKey(const Key('section_action')));
      expect(sectionActionTapped, equals(1));

      focusNode.requestFocus();
      await tester.pump();
      expect(focusNode.hasFocus, isTrue);

      await tester.tap(find.byKey(const Key('det_intl')));
      await tester.pump();
      expect(selectedDetent, equals('intl'));
    });
  });

  group('BraunSheetScaffold', () {
    testWidgets('supports dark/light shells, long scrollable content, narrow 180px, and bottom safe inset', (tester) async {
      var closed = 0;
      var saved = 0;

      for (final pal in [MorandiPalette.slateMist, MorandiPalette.oatKhaki]) {
        await tester.pumpWidget(
          _wrap(
            Align(
              alignment: Alignment.bottomCenter,
              child: BraunSheetScaffold(
                key: const Key('sheet_root'),
                palette: pal,
                title: '写词',
                closeButtonKey: const Key('sheet_close'),
                primaryButtonLabel: '保存并唱',
                primaryButtonKey: const Key('sheet_primary'),
                secondaryLinkLabel: '仅存词稿 ›',
                onClose: () => closed++,
                onPrimaryPressed: () => saved++,
                child: Column(
                  children: [
                    for (var i = 0; i < 40; i++)
                      SizedBox(height: 32, child: Text('歌词第 $i 行')),
                  ],
                ),
              ),
            ),
            size: const Size(390, 600),
            padding: EdgeInsets.zero,
          ),
        );
        final sheet0 = tester.getRect(find.byKey(const Key('sheet_root')));
        final btn0 = tester.getRect(find.byKey(const Key('sheet_primary')));
        final gap0 = sheet0.bottom - btn0.bottom;

        await tester.pumpWidget(
          _wrap(
            Align(
              alignment: Alignment.bottomCenter,
              child: BraunSheetScaffold(
                key: const Key('sheet_root'),
                palette: pal,
                title: '写词',
                closeButtonKey: const Key('sheet_close'),
                primaryButtonLabel: '保存并唱',
                primaryButtonKey: const Key('sheet_primary'),
                secondaryLinkLabel: '仅存词稿 ›',
                onClose: () => closed++,
                onPrimaryPressed: () => saved++,
                child: Column(
                  children: [
                    for (var i = 0; i < 40; i++)
                      SizedBox(height: 32, child: Text('歌词第 $i 行')),
                  ],
                ),
              ),
            ),
            size: const Size(390, 600),
            padding: const EdgeInsets.only(bottom: 34),
          ),
        );

        expect(tester.getSize(find.byKey(const Key('sheet_close'))), equals(const Size(44, 44)));
        final sheet34 = tester.getRect(find.byKey(const Key('sheet_root')));
        final btn34 = tester.getRect(find.byKey(const Key('sheet_primary')));
        final gap34 = sheet34.bottom - btn34.bottom;
        expect((gap34 - gap0 - 34.0).abs(), lessThanOrEqualTo(0.5));

        final beforeLastDy = tester.getTopLeft(find.text('歌词第 39 行')).dy;
        final scrollFinder = find.byType(SingleChildScrollView);
        await tester.drag(scrollFinder, const Offset(0, -400));
        await tester.pump();
        final scrollableState = tester.state<ScrollableState>(
          find.descendant(of: scrollFinder, matching: find.byType(Scrollable)),
        );
        final afterLastDy = tester.getTopLeft(find.text('歌词第 39 行')).dy;
        final afterBtnBottom = tester.getRect(find.byKey(const Key('sheet_primary'))).bottom;
        expect(scrollableState.position.pixels, greaterThan(0));
        expect(afterLastDy, lessThan(beforeLastDy));
        expect(afterBtnBottom, equals(btn34.bottom));
        expect(tester.takeException(), isNull);

        await tester.tap(find.byKey(const Key('sheet_close')));
        await tester.tap(find.byKey(const Key('sheet_primary')));
      }
      expect(closed, equals(2));
      expect(saved, equals(2));

      // Narrow 180px width zero overflow.
      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 180,
            child: BraunSheetScaffold(
              palette: MorandiPalette.celadonPorcelain,
              title: '超长抽屉标题防溢出验证',
              primaryButtonLabel: '保存并唱',
              secondaryLinkLabel: '仅存词稿 ›',
              child: Text('正文内容'),
            ),
          ),
          size: const Size(180, 500),
        ),
      );
      expect(tester.takeException(), isNull);
    });

    testWidgets('pins custom footer with bottom safe inset and top hairline when dividers enabled', (tester) async {
      await tester.pumpWidget(
        _wrap(
          Align(
            alignment: Alignment.bottomCenter,
            child: BraunSheetScaffold(
              key: const Key('custom_footer_sheet'),
              palette: MorandiPalette.slateMist,
              title: '创作台',
              showDividers: true,
              footer: const SizedBox(
                key: Key('custom_footer_widget'),
                height: 48,
                child: Row(
                  children: [
                    Expanded(child: Text('写一首歌')),
                    Expanded(child: Text('应用并播放')),
                  ],
                ),
              ),
              child: Column(
                children: [
                  for (var i = 0; i < 30; i++)
                    SizedBox(height: 32, child: Text('条目 $i')),
                ],
              ),
            ),
          ),
          size: const Size(390, 500),
          padding: const EdgeInsets.only(bottom: 24),
        ),
      );

      final sheetRect = tester.getRect(find.byKey(const Key('custom_footer_sheet')));
      final footerRect = tester.getRect(find.byKey(const Key('custom_footer_widget')));
      expect(sheetRect.bottom - footerRect.bottom, closeTo(40.0, 0.5));
      expect(footerRect.height, equals(48.0));

      final footerContainer = tester.widget<Container>(
        find.ancestor(
          of: find.byKey(const Key('custom_footer_widget')),
          matching: find.byType(Container),
        ).first,
      );
      final deco = footerContainer.decoration as BoxDecoration?;
      expect(deco?.border, isNotNull);

      await tester.drag(find.byType(SingleChildScrollView), const Offset(0, -300));
      await tester.pump();
      expect(tester.getRect(find.byKey(const Key('custom_footer_widget'))).bottom, equals(footerRect.bottom));
      expect(tester.takeException(), isNull);
    });
  });

  group('BraunLinearScale', () {
    testWidgets('uses opaque iconMuted for inactive labels, handles tap/slow-drag/cancel, and checks shouldRepaint', (tester) async {
      final changes = <double>[];
      final ends = <double>[];

      await tester.pumpWidget(
        _wrap(
          SingleChildScrollView(
            child: Column(
              children: [
                SizedBox(
                  width: 300,
                  child: BraunLinearScale(
                    key: const Key('linear_scale'),
                    palette: MorandiPalette.oatKhaki,
                    value: 0.5,
                    labels: const ['88.0', '98.0', '108.0'],
                    activeLabelIndex: 1,
                    onChanged: changes.add,
                    onChangeEnd: ends.add,
                  ),
                ),
                const SizedBox(height: 800),
              ],
            ),
          ),
        ),
      );

      final inactiveLabel = tester.widget<Text>(find.text('88.0'));
      expect(inactiveLabel.style?.color, equals(MorandiPalette.oatKhaki.iconMuted));

      final rect = tester.getRect(find.byKey(const Key('linear_scale')));
      // Direct tap commits once.
      await tester.tapAt(Offset(rect.left + 1, rect.top + 20));
      expect(changes, equals([0.0]));
      expect(ends, equals([0.0]));

      // Slow drag (press 200ms then horizontal drag) commits exactly 1 end.
      changes.clear();
      ends.clear();
      final slow = await tester.startGesture(Offset(rect.left + 40, rect.top + 20));
      await tester.pump(const Duration(milliseconds: 200));
      await slow.moveBy(const Offset(420, 0));
      await tester.pump();
      await slow.up();
      await tester.pump();
      expect(changes.last, equals(1.0));
      expect(ends, equals([1.0]));

      // Post-accept PointerCancelEvent suppresses end; subsequent drag commits once.
      changes.clear();
      ends.clear();
      final cancelledDrag = await tester.startGesture(Offset(rect.left + 60, rect.top + 20));
      await cancelledDrag.moveBy(const Offset(60, 0));
      await tester.pump();
      expect(changes, isNotEmpty);
      await cancelledDrag.cancel();
      await tester.pump();
      expect(ends, isEmpty);

      changes.clear();
      ends.clear();
      final normalDrag = await tester.startGesture(Offset(rect.left + 60, rect.top + 20));
      await normalDrag.moveBy(const Offset(80, 0));
      await tester.pump();
      await normalDrag.up();
      await tester.pump();
      expect(ends, hasLength(1));

      // Vertical scroll competition cancels horizontal drag without emitting end.
      changes.clear();
      ends.clear();
      await tester.dragFrom(Offset(rect.left + 120, rect.top + 20), const Offset(0, -180));
      await tester.pump();
      expect(ends, isEmpty);

      // Field-by-field shouldRepaint.
      final p1 = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('linear_scale')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(p1.shouldRepaint(p1), isFalse);

      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 300,
            child: BraunLinearScale(
              key: Key('linear_scale'),
              palette: MorandiPalette.oatKhaki,
              value: 0.7,
              divisions: 40,
            ),
          ),
        ),
      );
      final pValue = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('linear_scale')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(pValue.shouldRepaint(p1), isTrue);

      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 300,
            child: BraunLinearScale(
              key: Key('linear_scale'),
              palette: MorandiPalette.slateMist,
              value: 0.7,
              divisions: 40,
            ),
          ),
        ),
      );
      final pPal = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('linear_scale')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(pPal.shouldRepaint(pValue), isTrue);

      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 300,
            child: BraunLinearScale(
              key: Key('linear_scale'),
              palette: MorandiPalette.slateMist,
              value: 0.7,
              divisions: 20,
            ),
          ),
        ),
      );
      final pDiv = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('linear_scale')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(pDiv.shouldRepaint(pPal), isTrue);

      // Direct BraunLinearScale usage with 3 stage labels stays safe at 180px.
      await tester.pumpWidget(
        _wrap(
          SizedBox(
            width: 180,
            child: BraunLinearScale(
              key: const Key('boot_calibration_scale'),
              palette: MorandiPalette.sageAsh,
              value: 0.64,
              divisions: 40,
              labels: const ['01 校验', '02 装载', '03 就绪'],
              activeLabelIndex: 1,
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byType(BraunLinearScale), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  });

  group('BraunScriptStage', () {
    testWidgets('renders long Chinese lines, high-contrast context lines, and empty states safely', (tester) async {
      var tapped = 0;
      await tester.pumpWidget(
        _wrap(
          BraunScriptStage(
            palette: MorandiPalette.dustyRose,
            metaLabel: '未班车 · 副歌',
            metaAtTop: true,
            prevLine: '玻璃窗外霓虹缓缓后退',
            heroLines: const [
              '把这首没说完的话留在风里，穿过一整座雨夜霓虹与潮湿站台',
              '等天亮以前再轻轻唱给你听',
            ],
            nextLines: const ['耳机里只剩心跳和雨滴回音', '下一站无人下车'],
            onTap: () => tapped++,
          ),
        ),
      );

      final prev = tester.widget<Text>(find.text('玻璃窗外霓虹缓缓后退'));
      final next = tester.widget<Text>(find.text('下一站无人下车'));
      expect(prev.style!.color!.a, greaterThanOrEqualTo(0.77));
      expect(next.style!.color!.a, greaterThanOrEqualTo(0.71));

      await tester.tap(find.text('等天亮以前再轻轻唱给你听'));
      expect(tapped, equals(1));

      await tester.pumpWidget(
        _wrap(const BraunScriptStage(palette: MorandiPalette.celadonPorcelain)),
      );
      expect(tester.takeException(), isNull);
    });
  });

  group('BraunCrystalProgressBar', () {
    testWidgets('handles tap, slow drag, vertical cancel, narrow 180px, disabled mode, and field-by-field shouldRepaint', (tester) async {
      final starts = <double>[];
      final changes = <double>[];
      final ends = <double>[];

      await tester.pumpWidget(
        _wrap(
          SingleChildScrollView(
            child: Column(
              children: [
                SizedBox(
                  width: 300,
                  child: BraunCrystalProgressBar(
                    key: const Key('crystal_bar'),
                    palette: MorandiPalette.indigoInk,
                    progress: double.nan,
                    currentLabel: '00:14',
                    endLabel: '00:28',
                    onSeekStart: starts.add,
                    onSeekChanged: changes.add,
                    onSeekEnd: ends.add,
                  ),
                ),
                const SizedBox(height: 800),
              ],
            ),
          ),
        ),
      );

      final rect = tester.getRect(find.byKey(const Key('crystal_bar')));
      // 300dp normal width: end timecode hugs right edge.
      final endRect = tester.getRect(find.text('00:28'));
      expect((rect.right - endRect.right).abs(), lessThanOrEqualTo(1.0));

      // Direct tap emits exactly 1 start/change/end sequence.
      await tester.tapAt(Offset(rect.left + 150, rect.bottom - 20));
      expect(starts, hasLength(1));
      expect(changes, hasLength(1));
      expect(ends, hasLength(1));

      // Slow drag (press 200ms then horizontal drag) emits exactly 1 start & 1 end.
      starts.clear();
      changes.clear();
      ends.clear();
      final slow = await tester.startGesture(Offset(rect.left + 60, rect.bottom - 20));
      await tester.pump(const Duration(milliseconds: 200));
      await slow.moveBy(const Offset(500, 0));
      await tester.pump();
      await slow.up();
      await tester.pump();
      expect(starts, hasLength(1));
      expect(changes.last, equals(1.0));
      expect(ends, equals([1.0]));

      // Post-accept PointerCancelEvent suppresses onSeekEnd; subsequent drag commits once.
      starts.clear();
      changes.clear();
      ends.clear();
      final cancelledSeek = await tester.startGesture(Offset(rect.left + 60, rect.bottom - 20));
      await cancelledSeek.moveBy(const Offset(60, 0));
      await tester.pump();
      expect(changes, isNotEmpty);
      await cancelledSeek.cancel();
      await tester.pump();
      expect(ends, isEmpty);

      starts.clear();
      changes.clear();
      ends.clear();
      final normalSeek = await tester.startGesture(Offset(rect.left + 60, rect.bottom - 20));
      await normalSeek.moveBy(const Offset(80, 0));
      await tester.pump();
      await normalSeek.up();
      await tester.pump();
      expect(ends, hasLength(1));

      // Vertical scroll competition cancels without emitting onSeekEnd.
      starts.clear();
      changes.clear();
      ends.clear();
      await tester.dragFrom(Offset(rect.left + 120, rect.bottom - 20), const Offset(0, -180));
      await tester.pump();
      expect(ends, isEmpty);

      // Field-by-field shouldRepaint.
      final p1 = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('crystal_bar')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(p1.shouldRepaint(p1), isFalse);

      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 180,
            child: BraunCrystalProgressBar(
              key: Key('crystal_bar'),
              palette: MorandiPalette.indigoInk,
              progress: 0.72,
              divisions: 32,
              currentLabel: '00:20:59.999',
              endLabel: '01:59:59.999',
            ),
          ),
        ),
      );
      expect(tester.takeException(), isNull);
      final pProg = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('crystal_bar')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(pProg.shouldRepaint(p1), isTrue);
      // Disabled mode omits GestureDetector.
      expect(
        find.descendant(
          of: find.byKey(const Key('crystal_bar')),
          matching: find.byType(GestureDetector),
        ),
        findsNothing,
      );

      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 300,
            child: BraunCrystalProgressBar(
              key: Key('crystal_bar'),
              palette: MorandiPalette.oatKhaki,
              progress: 0.72,
              divisions: 32,
              currentLabel: '00:20',
              endLabel: '00:28',
            ),
          ),
        ),
      );
      final pPal = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('crystal_bar')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(pPal.shouldRepaint(pProg), isTrue);

      await tester.pumpWidget(
        _wrap(
          const SizedBox(
            width: 300,
            child: BraunCrystalProgressBar(
              key: Key('crystal_bar'),
              palette: MorandiPalette.oatKhaki,
              progress: 0.72,
              divisions: 16,
              currentLabel: '00:20',
              endLabel: '00:28',
            ),
          ),
        ),
      );
      final pDiv = tester
          .widget<CustomPaint>(
            find.descendant(
              of: find.byKey(const Key('crystal_bar')),
              matching: find.byType(CustomPaint),
            ),
          )
          .painter!;
      expect(pDiv.shouldRepaint(pPal), isTrue);
    });
  });

  group('MonotonicProgressLatch & BraunSignalTriad', () {
    test('latch is strictly monotonic, guards invalid floats, and resets', () {
      final latch = MonotonicProgressLatch();
      expect(latch.value, equals(0.0));
      expect(latch.update(double.nan), equals(0.0));
      expect(latch.update(double.infinity), equals(0.0));
      expect(latch.update(-0.5), equals(0.0));
      expect(latch.update(0.42), equals(0.42));
      expect(latch.update(0.18), equals(0.42));
      expect(latch.update(1.8), equals(1.0));
      expect(latch.update(0.9), equals(1.0));
      latch.reset();
      expect(latch.value, equals(0.0));
    });

    test('triadStatesForProgress maps thresholds accurately', () {
      expect(
        triadStatesForProgress(0.0),
        equals([TriadLedState.active, TriadLedState.idle, TriadLedState.idle]),
      );
      expect(
        triadStatesForProgress(0.30),
        equals([TriadLedState.done, TriadLedState.active, TriadLedState.idle]),
      );
      expect(
        triadStatesForProgress(0.75),
        equals([TriadLedState.done, TriadLedState.done, TriadLedState.active]),
      );
      expect(
        triadStatesForProgress(0.99),
        equals([TriadLedState.done, TriadLedState.done, TriadLedState.done]),
      );
      expect(
        triadStatesForProgress(0.1, allReady: true),
        equals([TriadLedState.done, TriadLedState.done, TriadLedState.done]),
      );
    });

    testWidgets('BraunSignalTriad renders and fires tap callback', (tester) async {
      var tapped = 0;
      await tester.pumpWidget(
        _wrap(
          BraunSignalTriad(
            palette: MorandiPalette.sageAsh,
            states: triadStatesForProgress(0.64),
            label: '下一首准备中 64%',
            emphasizeLabel: true,
            onTap: () => tapped++,
          ),
        ),
      );
      final label = tester.widget<Text>(find.text('下一首准备中 64%'));
      expect(label.style?.color, equals(MorandiPalette.sageAsh.accent));
      await tester.tap(find.text('下一首准备中 64%'));
      expect(tapped, equals(1));
    });
  });

  group('Zero background animation & single-table guards', () {
    test('app/lib contains zero legacy dual-table palette symbols', () {
      final dir = Directory('lib').existsSync()
          ? Directory('lib')
          : Directory('app/lib');
      final forbidden = RegExp(r'\b(oatAluminum|braunPalettes|byBraunIndex)\b');
      final violations = <String>[];
      for (final entity in dir.listSync(recursive: true)) {
        if (entity is! File || !entity.path.endsWith('.dart')) continue;
        final lines = entity.readAsLinesSync();
        for (var i = 0; i < lines.length; i++) {
          if (forbidden.hasMatch(lines[i])) {
            violations.add('${entity.path}:${i + 1}: ${lines[i].trim()}');
          }
        }
      }
      expect(
        violations,
        isEmpty,
        reason: 'Legacy dual-table palette symbols remain in app/lib:\n'
            '${violations.join('\n')}',
      );
    });

    test('all core/design files contain no AnimationController, TickerProvider, Ticker, or Timer', () {
      final dir = Directory('lib/core/design').existsSync()
          ? Directory('lib/core/design')
          : Directory('app/lib/core/design');
      expect(dir.existsSync(), isTrue);
      final files = dir
          .listSync()
          .whereType<File>()
          .where((f) => f.path.endsWith('.dart'))
          .toList()
        ..sort((a, b) => a.path.compareTo(b.path));
      expect(files, isNotEmpty);

      final forbidden = RegExp(
        r'\b(AnimationController|TickerProvider|Ticker|Timer)\b',
      );
      for (final file in files) {
        final codeOnly = file
            .readAsLinesSync()
            .where((line) => !line.trimLeft().startsWith('//'))
            .join('\n');
        expect(
          forbidden.hasMatch(codeOnly),
          isFalse,
          reason: '${file.path} must not contain AnimationController, TickerProvider, Ticker, or Timer',
        );
      }
    });
  });

  group('Disabled controls, system overlay & seed palette contrast', () {
    testWidgets('BraunDetentBar(enabled: false) ignores taps and disables InkWell', (
      tester,
    ) async {
      var changed = 0;
      await tester.pumpWidget(
        _wrap(
          BraunDetentBar<String>(
            palette: MorandiPalette.oatKhaki,
            selected: 'a',
            enabled: false,
            options: const [
              BraunDetentOption(value: 'a', label: 'A', key: Key('det_a')),
              BraunDetentOption(value: 'b', label: 'B', key: Key('det_b')),
            ],
            onChanged: (_) => changed++,
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('det_b')));
      await tester.pump();
      expect(changed, 0);
      final ink = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('det_b')),
          matching: find.byType(InkWell),
        ),
      );
      expect(ink.onTap, isNull);
    });

    testWidgets('SystemUiOverlayStyle uses light icons on dark shell and dark icons on light shells', (
      tester,
    ) async {
      Widget wrapLocalized(Widget home) => AppLanguageScope(
        controller: AppLanguageController(AppLanguage.zh),
        child: MaterialApp(
          locale: const Locale('zh', 'CN'),
          localizationsDelegates: AppStrings.localizationsDelegates,
          supportedLocales: AppStrings.supportedLocales,
          home: home,
        ),
      );

      // 1) Dark shell (slateMist)
      final darkBridge = FakeVoicePlatformBridge(
        defaultVoiceId: 'natural',
        voices: [
          VoiceItem.fromJson({
            'voice_id': 'natural',
            'display_name': 'Natural',
          }),
        ],
      );
      await tester.pumpWidget(
        wrapLocalized(BraunVoiceHome(key: const ValueKey('dark'), bridge: darkBridge)),
      );
      await tester.pumpAndSettle();
      final darkRegion = tester.widget<AnnotatedRegion<SystemUiOverlayStyle>>(
        find.byType(AnnotatedRegion<SystemUiOverlayStyle>).first,
      );
      expect(darkRegion.value.statusBarIconBrightness, Brightness.light);
      expect(darkRegion.value.systemNavigationBarIconBrightness, Brightness.light);
      expect(darkRegion.value.statusBarBrightness, Brightness.dark);

      // 2) Light aluminum (oatKhaki via fast_crisp)
      final oatBridge = FakeVoicePlatformBridge(
        defaultVoiceId: 'fast_crisp',
        voices: [
          VoiceItem.fromJson({
            'voice_id': 'fast_crisp',
            'display_name': 'Fast Crisp',
          }),
        ],
      );
      await tester.pumpWidget(
        wrapLocalized(BraunVoiceHome(key: const ValueKey('oat'), bridge: oatBridge)),
      );
      await tester.pumpAndSettle();
      final oatRegion = tester.widget<AnnotatedRegion<SystemUiOverlayStyle>>(
        find.byType(AnnotatedRegion<SystemUiOverlayStyle>).first,
      );
      expect(oatRegion.value.statusBarIconBrightness, Brightness.dark);
      expect(oatRegion.value.systemNavigationBarIconBrightness, Brightness.dark);
      expect(oatRegion.value.statusBarBrightness, Brightness.light);

      // 3) Light ceramic (celadonPorcelain via cached cold-start appearance)
      final coldGate = Completer<void>();
      final celadonBridge = FakeVoicePlatformBridge(
        initialization: coldGate.future,
        cachedPaletteKey: MorandiPalette.celadonPorcelain.key,
        cachedModality: 'music',
        cachedTitle: '专注白噪',
      );
      await tester.pumpWidget(
        wrapLocalized(
          BraunVoiceHome(key: const ValueKey('celadon'), bridge: celadonBridge),
        ),
      );
      await tester.pump();
      final celadonRegion = tester.widget<AnnotatedRegion<SystemUiOverlayStyle>>(
        find.byType(AnnotatedRegion<SystemUiOverlayStyle>).first,
      );
      expect(celadonRegion.value.statusBarIconBrightness, Brightness.dark);
      expect(
        celadonRegion.value.systemNavigationBarIconBrightness,
        Brightness.dark,
      );
      expect(celadonRegion.value.statusBarBrightness, Brightness.light);
      coldGate.complete();
      await tester.pumpAndSettle();
    });

    test(
      'MorandiPalette.fromSeed semantic tokens pass WCAG AA across full hue wheel',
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

    for (final pal in [
      MorandiPalette.oatKhaki,
      MorandiPalette.celadonPorcelain,
    ]) {
      testWidgets(
        'light shell real widgets meet composited WCAG AA >= 4.5:1 on ${pal.key}',
        (tester) async {
          double renderedContrast(Color fg, Color bg) =>
              _contrastRatio(_compositeOver(fg, bg), bg);
          Widget wrapZh(Widget home) => AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: MaterialApp(
              locale: const Locale('zh', 'CN'),
              localizationsDelegates: AppStrings.localizationsDelegates,
              supportedLocales: AppStrings.supportedLocales,
              home: Scaffold(body: home),
            ),
          );
          final station = FmStation.defaultStations.firstWhere(
            (s) => s.paletteIndex == pal.paletteIndex,
          );
          final tune = MusicTuneConfig(presetId: station.id);

          // 1) Thermal warning
          await tester.pumpWidget(
            wrapZh(
              InfinityFmCanvas(
                palette: pal,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: tune,
                  state: MusicPlaybackState.playing,
                  thermalLevel: 'severe',
                  durationMs: 28000,
                  positionMs: 5000,
                ),
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          );
          await tester.pump();
          final thermalColor = tester
              .widget<Text>(find.byKey(const Key('music_thermal_hint')))
              .style!
              .color!;
          expect(thermalColor, pal.warning);
          for (final stop in [pal.surfaceTop, pal.surfaceBottom]) {
            expect(
              renderedContrast(thermalColor, stop),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} thermal over $stop',
            );
          }

          // 2) Error text
          await tester.pumpWidget(
            wrapZh(
              InfinityFmCanvas(
                palette: pal,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: tune,
                  state: MusicPlaybackState.error,
                ),
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          );
          await tester.pump();
          final errorColor = tester
              .widget<Text>(find.byKey(const Key('music_status_text')))
              .style!
              .color!;
          expect(errorColor, pal.danger);
          for (final stop in [pal.surfaceTop, pal.surfaceBottom]) {
            expect(
              renderedContrast(errorColor, stop),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} error over $stop',
            );
          }

          // 3) Resume hints (both lines opaque and composited >= 4.5:1)
          await tester.pumpWidget(
            wrapZh(
              InfinityFmCanvas(
                palette: pal,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: tune,
                  state: MusicPlaybackState.idle,
                  resumeCandidate: const MusicCachedTrack(
                    id: 'c1',
                    title: '晨光',
                    presetId: 'morning_folk',
                    caption: 'acoustic guitar',
                    bpm: 102,
                    seed: 1,
                    durationMs: 28000,
                    sizeBytes: 1024,
                    createdAtMs: 1000,
                  ),
                  recentTrackCount: 3,
                ),
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          );
          await tester.pump();
          final resumeTexts = tester
              .widgetList<Text>(
                find.descendant(
                  of: find.byKey(const Key('music_resume_hint')),
                  matching: find.byType(Text),
                ),
              )
              .toList();
          expect(resumeTexts, hasLength(2));
          expect(resumeTexts[0].style?.color, pal.ink);
          expect(resumeTexts[1].style?.color, pal.inkSecondary);
          for (final stop in [pal.surfaceTop, pal.surfaceBottom]) {
            for (final t in resumeTexts) {
              expect(
                renderedContrast(t.style!.color!, stop),
                greaterThanOrEqualTo(4.5),
                reason: '${pal.key} resume "${t.data}" over $stop',
              );
            }
          }

          // 4) Up-next staged replay source badge (opaque pal.accent)
          await tester.pumpWidget(
            wrapZh(
              InfinityFmCanvas(
                palette: pal,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: tune,
                  state: MusicPlaybackState.playing,
                  prebuffering: true,
                  stagedReplayReady: true,
                  upNextSource: 'favorite',
                  durationMs: 28000,
                  positionMs: 5000,
                ),
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          );
          await tester.pump();
          final badgeColor = tester
              .widget<Text>(find.byKey(const Key('music_up_next_source_badge')))
              .style!
              .color!;
          expect(badgeColor, pal.accent);
          expect(badgeColor.a, 1.0);
          expect(
            renderedContrast(badgeColor, pal.surfaceMid),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key} up-next source badge over surfaceMid',
          );

          // 5) ReadingSettingsSheet version footer
          await tester.pumpWidget(
            wrapZh(
              Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open_settings'),
                  onPressed: () => showReadingSettings(
                    context: ctx,
                    palette: pal,
                    setup: const ReadingSetup(enabled: true, autoStart: false),
                    openBattery: () async => true,
                    openAutoStart: () async => true,
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open_settings')));
          await tester.pumpAndSettle();
          final versionColor = tester
              .widget<Text>(find.text('Bellbird $kBellbirdDisplayVersion'))
              .style!
              .color!;
          expect(versionColor, pal.iconMuted);
          expect(versionColor.a, 1.0);
          expect(
            renderedContrast(versionColor, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key} version footer over sheetBackground',
          );
          await tester.binding.handlePopRoute();
          await tester.pumpAndSettle();

          // 6) RoleTrim title, subheading & voice consent text over editorGradient
          final roleApi = FakeRoles();
          final clip = ReferenceClip(
            1,
            'sample.wav',
            12000,
            const [0.2, 0.6, 0.8, 0.4, 0.7, 0.3],
          );
          await tester.pumpWidget(
            wrapZh(
              RoleTrim(
                clip: clip,
                palette: pal,
                api: roleApi,
                name: '测试角色',
              ),
            ),
          );
          await tester.pumpAndSettle();
          final s = AppStrings.forLocale(const Locale('zh', 'CN'));
          final trimTitleColor =
              tester.widget<Text>(find.text(s.trimVoiceTitle)).style!.color!;
          final subheadingColor =
              tester.widget<Text>(find.text(s.trimSubheading)).style!.color!;
          final consentColor =
              tester.widget<Text>(find.text(s.voiceConsentLabel)).style!.color!;
          expect(trimTitleColor, pal.ink);
          expect(subheadingColor, pal.inkSecondary);
          expect(consentColor, pal.inkSecondary);
          for (final stop in pal.editorGradient.colors) {
            expect(renderedContrast(trimTitleColor, stop), greaterThanOrEqualTo(4.5));
            expect(renderedContrast(subheadingColor, stop), greaterThanOrEqualTo(4.5));
            expect(renderedContrast(consentColor, stop), greaterThanOrEqualTo(4.5));
          }
        },
      );
    }
  });
}
