import 'dart:async';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_radio_poster.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:flutter/services.dart';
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

Widget _wrapApp(
  Widget home, {
  AppLanguageController? lang,
}) {
  final controller = lang ?? AppLanguageController(AppLanguage.zh);
  return AppLanguageScope(
    controller: controller,
    child: MaterialApp(
      locale: const Locale('zh', 'CN'),
      localizationsDelegates: AppStrings.localizationsDelegates,
      supportedLocales: AppStrings.supportedLocales,
      home: home,
    ),
  );
}

void main() {
  group('Wave 6C-2 R1 P1 #1: SystemUiOverlayStyle adapts to light/dark shell', () {
    testWidgets('dark shell uses light icons; oatKhaki and celadonPorcelain use dark icons', (
      tester,
    ) async {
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
        _wrapApp(BraunVoiceHome(key: const ValueKey('dark'), bridge: darkBridge)),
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
        _wrapApp(BraunVoiceHome(key: const ValueKey('oat'), bridge: oatBridge)),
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
        _wrapApp(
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
  });

  group('Wave 6C-2 R1 P1 #2 & P2 #6: Light-shell contrast for alerts, resume, badges & version', () {
    for (final pal in [
      MorandiPalette.oatKhaki,
      MorandiPalette.celadonPorcelain,
    ]) {
      testWidgets(
        'InfinityFmCanvas thermal warning, error, and resume hints pass WCAG AA >= 4.5:1 on ${pal.key}',
        (tester) async {
          final station = FmStation.defaultStations.firstWhere(
            (s) => s.paletteIndex == pal.paletteIndex,
          );
          final tune = MusicTuneConfig(presetId: station.id);

          // Thermal degraded branch.
          await tester.pumpWidget(
            _wrapApp(
              Scaffold(
                body: InfinityFmCanvas(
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
            ),
          );
          await tester.pump();
          final thermalText = tester.widget<Text>(
            find.byKey(const Key('music_thermal_hint')),
          );
          expect(thermalText.style?.color, const Color(0xFF7D3B00));
          for (final stop in [pal.surfaceTop, pal.surfaceBottom]) {
            expect(
              _contrastRatio(thermalText.style!.color!, stop),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} thermal over $stop',
            );
          }

          // Error branch.
          await tester.pumpWidget(
            _wrapApp(
              Scaffold(
                body: InfinityFmCanvas(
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
            ),
          );
          await tester.pump();
          final errorText = tester.widget<Text>(
            find.byKey(const Key('music_status_text')),
          );
          expect(errorText.style?.color, const Color(0xFF93241E));
          for (final stop in [pal.surfaceTop, pal.surfaceBottom]) {
            expect(
              _contrastRatio(errorText.style!.color!, stop),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} error over $stop',
            );
          }

          // Idle resume hint + cache subhint use opaque pal.ink & pal.inkSecondary.
          await tester.pumpWidget(
            _wrapApp(
              Scaffold(
                body: InfinityFmCanvas(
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
                _contrastRatio(t.style!.color!, stop),
                greaterThanOrEqualTo(4.5),
                reason: '${pal.key} resume "${t.data}" over $stop',
              );
            }
          }

          // Up-next staged replay badge uses opaque pal.accent.
          await tester.pumpWidget(
            _wrapApp(
              Scaffold(
                body: InfinityFmCanvas(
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
            ),
          );
          await tester.pump();
          final badge = tester.widget<Text>(
            find.byKey(const Key('music_up_next_source_badge')),
          );
          expect(badge.style?.color, pal.accent);
          expect(badge.style!.color!.a, 1.0);
        },
      );

      testWidgets(
        'ReadingSettingsSheet version footer uses opaque iconMuted with >= 4.5:1 on ${pal.key}',
        (tester) async {
          await tester.pumpWidget(
            _wrapApp(
              Scaffold(
                body: Builder(
                  builder: (ctx) => TextButton(
                    key: const Key('open_settings'),
                    onPressed: () => showReadingSettings(
                      context: ctx,
                      palette: pal,
                      setup: const ReadingSetup(
                        enabled: true,
                        autoStart: false,
                      ),
                      openBattery: () async => true,
                      openAutoStart: () async => true,
                    ),
                    child: const Text('open'),
                  ),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open_settings')));
          await tester.pumpAndSettle();
          final versionText = tester.widget<Text>(
            find.text('Bellbird $kBellbirdDisplayVersion'),
          );
          expect(versionText.style?.color, pal.iconMuted);
          expect(versionText.style!.color!.a, 1.0);
          expect(
            _contrastRatio(versionText.style!.color!, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
          );
        },
      );
    }
  });

  group('Wave 6C-2 R1 P2 #3 & #5: Poster dark-glass bright accent & exact Kotlin ARGB parity', () {
    test('all 8 poster themes keep glassAccent >= 6:1 on glassBg and exact Kotlin fixture bytes', () {
      const expectedKotlinHex = [
        // (grillePlate, dotOff) matching MusicWave5PunchPosterTest.kt 1:1
        (0xFF271314, 0xFF392123), // 0 dustyRose
        (0xFF0A1C26, 0xFF172C38), // 1 slateMist
        (0xFF091E17, 0xFF162F26), // 2 sageAsh
        (0xFFEADFCE, 0xFFDED3C1), // 3 oatKhaki
        (0xFF1A1627, 0xFF2A2539), // 4 lilacSmoke
        (0xFF26140D, 0xFF38231A), // 5 terracotta
        (0xFFD3E4E5, 0xFFC7D8D9), // 6 celadonPorcelain
        (0xFF121A27, 0xFF1F2939), // 7 indigoInk
      ];
      for (var i = 0; i < 8; i++) {
        final pal = MorandiPalette.byIndex(i);
        final theme = BraunRadioChassisTheme.fromPalette(pal);
        expect(
          _contrastRatio(theme.glassAccent, theme.glassBg),
          greaterThanOrEqualTo(6.0),
          reason: '${pal.key} glassAccent on glassBg',
        );
        expect(
          theme.grillePlate.toARGB32(),
          equals(expectedKotlinHex[i].$1),
          reason: '${pal.key} grillePlate exact ARGB',
        );
        expect(
          theme.dotOff.toARGB32(),
          equals(expectedKotlinHex[i].$2),
          reason: '${pal.key} dotOff exact ARGB',
        );
        if (pal.isLight) {
          expect(theme.glassAccent, isNot(equals(theme.accent)));
        } else {
          expect(theme.glassAccent, equals(theme.accent));
        }
      }
    });
  });

  group('Wave 6C-2 R1 P2 #4: Legacy built-in poster import preserves poster paletteIndex', () {
    testWidgets('importing built-in poster overrides snapshot palette without mutating defaults', (
      tester,
    ) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          modelName: 'ace_flash.bbpack',
          htpActive: true,
        ),
      )..onPickAndDecodePoster = () async => (
        ok: true,
        code: 'OK',
        tier: 0,
        rotationDeg: 0,
        payload: <String, Object?>{
          'isTrack': true,
          'isRolling': false,
          'usesBuiltinCaption': true,
          'paletteIndex': 7, // indigoInk (differs from default lofi_piano=1)
          'frequencyMhz': 88.4,
          'bpm': 84,
          'builtinStationIdx': 0, // lofi_piano
          'seed': 777,
          'title': '深夜钢琴',
          'stationName': '',
          'caption': '',
          'lyrics': '',
        },
      );
      final ctrl = MusicRadioController(bridge: bridge);
      addTearDown(ctrl.dispose);
      final lang = AppLanguageController(AppLanguage.zh);
      late BuildContext savedCtx;
      final coord = InfinityFmFlowCoordinator(
        controller: ctrl,
        bridge: bridge,
        isMounted: () => true,
        getContext: () => savedCtx,
        getLanguageController: () => lang,
        showSnack: (_) {},
      );
      addTearDown(coord.dispose);

      await tester.pumpWidget(
        _wrapApp(
          lang: lang,
          Scaffold(
            body: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const SizedBox.shrink();
              },
            ),
          ),
        ),
      );

      final fut = coord.importPoster();
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('radio_import_play_now_btn')));
      await tester.pumpAndSettle();
      await fut;

      expect(ctrl.tune.station.id, 'lofi_piano');
      expect(ctrl.tune.station.paletteIndex, 7);
      expect(ctrl.palette, equals(MorandiPalette.indigoInk));
      // Official default table MUST remain unmodified.
      expect(FmStation.defaultStations.first.paletteIndex, 1);
      expect(bridge.musicStartCalls, hasLength(1));
      expect(bridge.musicStartCalls.first.seed, 777);
    });
  });
}
