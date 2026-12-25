import 'dart:async';
import 'dart:math' as math;

import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/player/braun_dot_matrix_wave.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_punch_codec.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

double _relativeLuminance(Color c) {
  double ch(double v) =>
      v <= 0.03928 ? v / 12.92 : math.pow((v + 0.055) / 1.055, 2.4).toDouble();
  return 0.2126 * ch(c.r) + 0.7152 * ch(c.g) + 0.0722 * ch(c.b);
}

double _contrastRatio(Color a, Color b) {
  final l1 = _relativeLuminance(a);
  final l2 = _relativeLuminance(b);
  return (math.max(l1, l2) + 0.05) / (math.min(l1, l2) + 0.05);
}

EngineStatus _musicReady() => const EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

class _DelayedActivationBridge extends FakeVoicePlatformBridge {
  _DelayedActivationBridge({super.engineStatus}) : super(voices: const []);

  Completer<String?>? studioLoadGate;
  Completer<bool>? studioSaveGate;
  Completer<void>? stopGate;
  int studioSaveCalls = 0;

  void setEngineStatus(EngineStatus next) {
    engineStatus = next;
  }

  @override
  Future<String?> musicLoadStudioJson() async {
    final gate = studioLoadGate;
    if (gate != null && !gate.isCompleted) {
      return gate.future;
    }
    return musicStudioJson;
  }

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    studioSaveCalls++;
    final gate = studioSaveGate;
    if (gate != null && !gate.isCompleted) {
      final ok = await gate.future;
      if (ok) musicStudioJson = json;
      return ok;
    }
    musicStudioJson = json;
    return true;
  }

  @override
  Future<void> musicStop() async {
    final gate = stopGate;
    if (gate != null && !gate.isCompleted) {
      await gate.future;
    }
    await super.musicStop();
  }
}

class _StatefulProbe extends StatefulWidget {
  const _StatefulProbe({super.key});

  @override
  State<_StatefulProbe> createState() => _StatefulProbeState();
}

class _StatefulProbeState extends State<_StatefulProbe> {
  @override
  Widget build(BuildContext context) => const SizedBox.shrink();
}

Widget _app({
  required Widget home,
  AppLanguageController? lang,
  Locale locale = const Locale('zh', 'CN'),
  bool disableAnimations = false,
}) {
  final core = MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    builder: disableAnimations
        ? (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(disableAnimations: true),
            child: child!,
          )
        : null,
    home: home,
  );
  return lang == null ? core : AppLanguageScope(controller: lang, child: core);
}

void main() {
  group('Wave 7E top-down audit fixes', () {
    testWidgets(
      'F01: FM transport controls stay disabled until activate() settles so empty library onboarding cannot be bypassed',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        bridge.studioLoadGate = Completer<String?>();
        final lang = AppLanguageController(AppLanguage.zh);

        await tester.pumpWidget(
          _app(lang: lang, home: BraunVoiceHome(bridge: bridge)),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 20));

        // Before activate() settles, tapping FM play must NOT start generation.
        final playBtn = find.byKey(const Key('music_play_btn'));
        expect(playBtn, findsOneWidget);
        await tester.tap(playBtn, warnIfMissed: false);
        await tester.pump();
        expect(bridge.musicStartCalls, isEmpty);

        // Once activate() finishes on an empty library, onboarding appears cleanly.
        bridge.studioLoadGate!.complete(null);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('fm_onboarding_page')),
          findsOneWidget,
        );
        expect(bridge.musicStartCalls, isEmpty);
      },
    );

    testWidgets(
      'F02: First-time cold tuning can stop back to idle and start next cold tune with slim progress bar and no Skip link',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final lang = AppLanguageController(AppLanguage.zh);

        await tester.pumpWidget(
          _app(lang: lang, home: BraunVoiceHome(bridge: bridge)),
        );
        await tester.pumpAndSettle();

        // Start first-time cold tuning from onboarding -> Skip hidden, progress strip shown.
        expect(
          find.byKey(const Key('fm_onboarding_page')),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('fm_onboarding_load_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 20));
        expect(bridge.musicStartCalls.length, 1);
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );

        // Manually stop back to idle before first audio arrives.
        await tester.tap(find.byKey(const Key('music_play_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 20));

        // Now trigger a daily cold switch via Tune sheet to another station ->
        // Skip remains removed and slim progress strip is active.
        await tester.tap(find.byKey(const Key('music_tune_btn')));
        await tester.pumpAndSettle();
        final ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        ruler.onSelectStation!(FmStation.byId('rainy_jazz'));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 20));

        expect(bridge.musicStartCalls.length, 2);
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'F05: Write Song promotes atomically only on start success and keeps draft private on start failure',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_write'),
                    onPressed: () =>
                        unawaited(coordinator.openWriteSongSheet()),
                    child: const Text('write'),
                  ),
                );
              },
            ),
          ),
        );

        // (1) Failure path: musicStart fails -> draft saved ONCE and stays private (inRadioPool == false).
        bridge.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '启动失败草稿',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '这句暂时没唱出来',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();

        final failedDraft = ctrl.lyricsNotebook.firstWhere(
          (d) => d.title == '启动失败草稿',
        );
        expect(failedDraft.inRadioPool, isFalse);
        expect(bridge.studioSaveCalls, 1);

        // (2) Success path: retry singing existing private draft -> singLyricImmediately promotes atomically.
        bridge.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
        await ctrl.singLyricImmediately(failedDraft.id);
        expect(ctrl.studio.lyricById(failedDraft.id)?.inRadioPool, isTrue);
        expect(bridge.studioSaveCalls, 2);
      },
    );

    testWidgets(
      'F05/Tune: RadioTuneSheet promotes private draft atomically via singLyricImmediately when editing tune + lyric together and keeps private on failure',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '调频原子词',
          rawLyrics: '[verse]\n晚风吹过电台',
        ))!;
        expect(draft.inRadioPool, isFalse);
        await ctrl.lockLyric(draft.id, startImmediately: false);

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_tune'),
                    onPressed: () => unawaited(coordinator.openTuneSheet()),
                    child: const Text('tune'),
                  ),
                );
              },
            ),
          ),
        );

        // Fail start while changing caption + submitting private draft -> stays private.
        bridge.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'midnight tape synth',
        );
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isFalse);
        expect(ctrl.tune.customCaption, 'midnight tape synth');

        // Retry with start succeeding -> atomically promoted.
        bridge.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isTrue);
      },
    );

    testWidgets(
      'F06: External station switch during delayed saveLyricDraft aborts late singLyricImmediately on close',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_write'),
                    onPressed: () =>
                        unawaited(coordinator.openWriteSongSheet()),
                    child: const Text('write'),
                  ),
                );
              },
            ),
          ),
        );

        bridge.studioSaveGate = Completer<bool>();
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '迟到回调词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '不要抢回播放',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();

        // Simulate external station switch while persistence is pending.
        await ctrl.selectStation('city_pop', startImmediately: false);
        bridge.studioSaveGate!.complete(true);
        await tester.pumpAndSettle();

        expect(ctrl.station.id, 'city_pop');
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(bridge.musicStartCalls, isEmpty);
      },
    );

    testWidgets(
      'F11: Default unfiltered recent cache list & count dedupe favorite-first by id/canonicalId/legacy tuple',
      (tester) async {
        final favCanon = const MusicFavorite(
          id: 'fav_1',
          title: '收藏版-共享规范ID',
          presetId: 'lofi_piano',
          seed: 10,
          bpm: 84,
          caption: 'piano',
          durationMs: 29600,
          sizeBytes: 1024,
          createdAtMs: 1,
          canonicalId: 'canon_dup',
        );
        final favLegacy = const MusicFavorite(
          id: 'fav_2',
          title: '收藏版-旧键',
          presetId: 'rainy_jazz',
          seed: 77,
          bpm: 92,
          caption: 'jazz',
          durationMs: 20000,
          sizeBytes: 1024,
          createdAtMs: 2,
          lyricId: 'l1',
        );
        final recentDupId = const MusicCachedTrack(
          id: 'fav_1',
          title: '重复ID缓存',
          presetId: 'lofi_piano',
          seed: 99,
          bpm: 84,
          caption: 'piano',
          durationMs: 29600,
          sizeBytes: 1024,
          createdAtMs: 3,
          lastAccessedAtMs: 3,
        );
        final recentDupCanon = const MusicCachedTrack(
          id: 'cache_canon_dup',
          title: '重复规范ID缓存',
          presetId: 'lofi_piano',
          seed: 88,
          bpm: 84,
          caption: 'piano',
          durationMs: 29600,
          sizeBytes: 1024,
          createdAtMs: 4,
          lastAccessedAtMs: 4,
          canonicalId: 'canon_dup',
        );
        final recentDupLegacy = const MusicCachedTrack(
          id: 'cache_legacy_dup',
          title: '重复旧键缓存',
          presetId: 'rainy_jazz',
          seed: 77,
          bpm: 92,
          caption: 'jazz',
          durationMs: 20000,
          sizeBytes: 1024,
          createdAtMs: 5,
          lastAccessedAtMs: 5,
          lyricId: 'l1',
        );
        final recentUnique = const MusicCachedTrack(
          id: 'cache_unique',
          title: '唯一热缓存曲',
          presetId: 'city_pop',
          seed: 300,
          bpm: 112,
          caption: 'synth',
          durationMs: 25000,
          sizeBytes: 1024,
          createdAtMs: 6,
          lastAccessedAtMs: 6,
          canonicalId: 'canon_unique',
        );
        final recentUniqueDup = const MusicCachedTrack(
          id: 'cache_unique_copy',
          title: '唯一热缓存重复副本',
          presetId: 'city_pop',
          seed: 301,
          bpm: 112,
          caption: 'synth',
          durationMs: 25000,
          sizeBytes: 1024,
          createdAtMs: 7,
          lastAccessedAtMs: 7,
          canonicalId: 'canon_unique',
        );

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_lib'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  favorites: [favCanon, favLegacy],
                  recentTracks: [
                    recentDupId,
                    recentDupCanon,
                    recentDupLegacy,
                    recentUnique,
                    recentUniqueDup,
                  ],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onPromoteCachedToFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();

        // Collapsed toggle count MUST be 1 (only cache_unique survives dedupe).
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_recent_cache_toggle')),
            matching: find.textContaining('1'),
          ),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
        await tester.pumpAndSettle();
        expect(find.text('唯一热缓存曲'), findsOneWidget);
        expect(find.text('重复ID缓存'), findsNothing);
        expect(find.text('重复规范ID缓存'), findsNothing);
        expect(find.text('重复旧键缓存'), findsNothing);
        expect(find.text('唯一热缓存重复副本'), findsNothing);
        expect(
          find.byKey(const Key('radio_recent_promote_cache_unique')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'F15: PaletteTransitionScope snaps straight to targetPalette when instant or disableAnimations is true',
      (tester) async {
        final seenPalettes = <MorandiPalette>[];
        await tester.pumpWidget(
          _app(
            home: PaletteTransitionScope(
              fromPalette: MorandiPalette.slateMist,
              targetPalette: MorandiPalette.dustyRose,
              epoch: 'e1',
              instant: true,
              builder: (_, pal) {
                seenPalettes.add(pal);
                return const SizedBox.shrink();
              },
            ),
          ),
        );
        expect(seenPalettes.last, equals(MorandiPalette.dustyRose));

        seenPalettes.clear();
        await tester.pumpWidget(
          _app(
            disableAnimations: true,
            home: PaletteTransitionScope(
              fromPalette: MorandiPalette.slateMist,
              targetPalette: MorandiPalette.sageAsh,
              epoch: 'e2',
              builder: (_, pal) {
                seenPalettes.add(pal);
                return const SizedBox.shrink();
              },
            ),
          ),
        );
        expect(seenPalettes.last, equals(MorandiPalette.sageAsh));
      },
    );

    test(
      'WCAG AA: all 8 palettes clear iconMuted >= 4.5:1 on surfaceTop/surfaceMid/surfaceBottom/sheetBackground & disabled BraunPrimaryButton clears >= 4.5:1',
      () {
        for (final pal in MorandiPalette.allPalettes) {
          for (final bg in [
            pal.surfaceTop,
            pal.surfaceMid,
            pal.surfaceBottom,
            pal.sheetBackground,
          ]) {
            expect(
              _contrastRatio(pal.iconMuted, bg),
              greaterThanOrEqualTo(4.5),
              reason: '${pal.key} iconMuted over $bg',
            );
          }

          final disabledBg = Color.alphaBlend(
            pal.ctaFill.withValues(alpha: 0.62),
            pal.sheetBackground,
          );
          final disabledFg = Color.alphaBlend(
            pal.ctaInk.withValues(alpha: 0.92),
            disabledBg,
          );
          expect(
            _contrastRatio(disabledFg, disabledBg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key} disabled BraunPrimaryButton',
          );
        }
      },
    );

    test('Copy & duration alignment across 4 locales', () {
      for (final s in [AppStrings.zh, AppStrings.en, AppStrings.es, AppStrings.th]) {
        expect(s.radioStatusSavedClip, isNot(contains('30')));
        expect(s.radioDeleteLyricTooltip, isNot(equals(s.radioDeleteFavoriteTooltip)));
        expect(s.closeTooltip, isNotEmpty);
        expect(s.radioWaveformSemantics, isNotEmpty);
      }

      const fav = MusicFavorite(
        id: 'f_dur',
        title: 't',
        presetId: 'lofi_piano',
        seed: 1,
        bpm: 84,
        caption: 'c',
        durationMs: 29600,
        sizeBytes: 1024,
        createdAtMs: 0,
      );
      expect(fav.formattedDuration, equals(formatRadioTimecode(29600)));
      expect(fav.formattedDuration, equals('00:29'));
    });

    testWidgets(
      'Localized semantics labels (sheet close, waveform), lyric delete tooltip, and danger save-failed triad',
      (tester) async {
        final handle = tester.ensureSemantics();
        try {
          // Localized sheet close & waveform semantics in Chinese.
          await tester.pumpWidget(
            _app(
              locale: const Locale('zh', 'CN'),
              home: Scaffold(
                body: Column(
                  children: [
                    BraunSheetScaffold(
                      palette: MorandiPalette.slateMist,
                      title: '标题',
                      child: const SizedBox(height: 10),
                    ),
                    const BraunDotMatrixWave(
                      palette: MorandiPalette.slateMist,
                      state: MusicPlaybackState.idle,
                      progress: 0.3,
                      bufferedProgress: 0.5,
                      amplitude: 0,
                      peaks: [0.2, 0.5, 0.3],
                      seekableMs: 10000,
                    ),
                  ],
                ),
              ),
            ),
          );
          expect(find.bySemanticsLabel('关闭'), findsOneWidget);
          expect(find.bySemanticsLabel('音频波形'), findsOneWidget);

          // English semantics.
          await tester.pumpWidget(
            _app(
              locale: const Locale('en', 'US'),
              home: Scaffold(
                body: Column(
                  children: [
                    BraunSheetScaffold(
                      palette: MorandiPalette.slateMist,
                      title: 'Title',
                      child: const SizedBox(height: 10),
                    ),
                    const BraunDotMatrixWave(
                      palette: MorandiPalette.slateMist,
                      state: MusicPlaybackState.idle,
                      progress: 0.3,
                      bufferedProgress: 0.5,
                      amplitude: 0,
                      peaks: [0.2, 0.5, 0.3],
                      seekableMs: 10000,
                    ),
                  ],
                ),
              ),
            ),
          );
          expect(find.bySemanticsLabel('Close'), findsOneWidget);
          expect(find.bySemanticsLabel('Audio waveform'), findsOneWidget);

          // Save-failed triad uses pal.danger with emphasized active lamp.
          await tester.pumpWidget(
            _app(
              locale: const Locale('zh', 'CN'),
              home: Scaffold(
                body: InfinityFmCanvas(
                  palette: MorandiPalette.slateMist,
                  onOpenTune: () {},
                  onFavorite: () {},
                  viewState: InfinityFmViewState(
                    station: FmStation.defaultStations.first,
                    tune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    state: MusicPlaybackState.idle,
                    saveFailedBanner: true,
                  ),
                ),
              ),
            ),
          );
          final triad = tester.widget<BraunSignalTriad>(
            find.byType(BraunSignalTriad),
          );
          expect(triad.colorOverride, equals(MorandiPalette.slateMist.danger));
          expect(triad.emphasizeLabel, isTrue);
          expect(triad.states.first, equals(TriadLedState.active));

          // Lyric delete button uses radioDeleteLyricTooltip (not favorite tooltip).
          final userDraft = const LyricDraft(
            id: 'draft_tip',
            title: '提示词',
            rawLyrics: '[verse]\n测试删除提示',
            isBuiltIn: false,
            inRadioPool: false,
          );
          await tester.pumpWidget(
            _app(
              locale: const Locale('zh', 'CN'),
              home: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open_lib_tip'),
                  onPressed: () => showRadioStationLibrarySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    lyrics: [userDraft],
                    initialTab: 1,
                    playingFavoriteId: null,
                    onPlayFavorite: (_) {},
                    onDeleteFavorite: (_) async => true,
                    onDeleteLyric: (_) async => true,
                    onSelectLyric: (_) {},
                    onSwitchToInstrumental: () {},
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open_lib_tip')));
          await tester.pumpAndSettle();
          final deleteBtn = tester.widget<IconButton>(
            find.byKey(Key('radio_lyric_delete_${userDraft.id}')),
          );
          expect(deleteBtn.tooltip, equals(AppStrings.zh.radioDeleteLyricTooltip));
        } finally {
          handle.dispose();
        }
      },
    );

    testWidgets(
      'P1-1: Delayed saveLyricDraft aborts late sing/promotion on playing->paused, same-station Take switch, and does not false-abort on idle loadSessionHistory()',
      (tester) async {
        // (1) playing -> paused during delayed save
        {
          final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
          final ctrl = MusicRadioController(
            bridge: bridge,
            channelWarmupDebounce: Duration.zero,
          );
          addTearDown(ctrl.dispose);
          await ctrl.activate();
          await ctrl.togglePlayPause();
          final segId = ctrl.segmentId;
          bridge.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.playing,
              segmentId: segId,
              presetId: ctrl.station.id,
              positionMs: 2000,
              durationMs: 24000,
              seekableMs: 24000,
            ),
          );
          await tester.pump();
          expect(ctrl.state, MusicPlaybackState.playing);

          final lang = AppLanguageController(AppLanguage.zh);
          late BuildContext rootCtx;
          final coordinator = InfinityFmFlowCoordinator(
            controller: ctrl,
            bridge: bridge,
            isMounted: () => true,
            getContext: () => rootCtx,
            getLanguageController: () => lang,
            showSnack: (_) {},
          );
          addTearDown(coordinator.dispose);
          await tester.pumpWidget(
            _app(
              lang: lang,
              home: Builder(
                builder: (ctx) {
                  rootCtx = ctx;
                  return Scaffold(
                    body: TextButton(
                      key: const Key('open_write_pause'),
                      onPressed: () =>
                          unawaited(coordinator.openWriteSongSheet()),
                      child: const Text('write'),
                    ),
                  );
                },
              ),
            ),
          );
          bridge.studioSaveGate = Completer<bool>();
          await tester.tap(find.byKey(const Key('open_write_pause')));
          await tester.pumpAndSettle();
          await tester.enterText(
            find.byKey(const Key('stationery_title_field')),
            '暂停中断词',
          );
          await tester.enterText(
            find.byKey(const Key('stationery_block_field_0')),
            '不要恢复播放',
          );
          await tester.pumpAndSettle();
          final startsBefore = bridge.musicStartCalls.length;
          await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
          await tester.pump();
          await ctrl.togglePlayPause(); // playing -> paused
          bridge.studioSaveGate!.complete(true);
          await tester.pumpAndSettle();
          expect(bridge.musicStartCalls.length, startsBefore);
          expect(
            ctrl.lyricsNotebook
                .firstWhere((d) => d.title == '暂停中断词')
                .inRadioPool,
            isFalse,
          );
        }

        // (2) Same-station Take switch during delayed save
        {
          final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
          final ctrl = MusicRadioController(
            bridge: bridge,
            channelWarmupDebounce: Duration.zero,
          );
          addTearDown(ctrl.dispose);
          await ctrl.activate();
          final locked = (await ctrl.saveLyricDraft(
            title: '同台切版词',
            rawLyrics: '[verse]\n第一句词',
          ))!;
          await ctrl.lockLyric(locked.id, startImmediately: true);
          final seg1 = ctrl.segmentId;
          bridge.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.playing,
              segmentId: seg1,
              presetId: ctrl.station.id,
              positionMs: 2000,
              durationMs: 20000,
              seekableMs: 20000,
            ),
          );
          await tester.pump();
          await ctrl.rerollLockedLyric();
          final seg2 = ctrl.segmentId;
          bridge.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.playing,
              segmentId: seg2,
              presetId: ctrl.station.id,
              positionMs: 2000,
              durationMs: 20000,
              seekableMs: 20000,
            ),
          );
          await tester.pump();
          final take1 = ctrl
              .takesForLyric(locked.id, revision: locked.revision)
              .firstWhere((t) => t.takeIndex == 1);
          // Inject real playable cached track for Take #1 so selectTake succeeds
          // and stays playing (never aborting due to NOT_FOUND error).
          bridge.musicSessionHistory = MusicSessionHistory(
            tracks: [
              MusicCachedTrack(
                id: take1.segmentId,
                title: '同台切版词 #1',
                presetId: ctrl.station.id,
                seed: take1.seed,
                bpm: 84,
                caption: 'warm piano',
                durationMs: 20000,
                sizeBytes: 1024000,
                createdAtMs: 1700000000000,
                lastAccessedAtMs: 1700000001000,
                lyricId: locked.id,
                isVocal: true,
              ),
            ],
          );
          await ctrl.loadSessionHistory();

          final lang = AppLanguageController(AppLanguage.zh);
          late BuildContext rootCtx;
          final coordinator = InfinityFmFlowCoordinator(
            controller: ctrl,
            bridge: bridge,
            isMounted: () => true,
            getContext: () => rootCtx,
            getLanguageController: () => lang,
            showSnack: (_) {},
          );
          addTearDown(coordinator.dispose);
          await tester.pumpWidget(
            _app(
              lang: lang,
              home: Builder(
                builder: (ctx) {
                  rootCtx = ctx;
                  return Scaffold(
                    body: TextButton(
                      key: const Key('open_write_take'),
                      onPressed: () =>
                          unawaited(coordinator.openWriteSongSheet()),
                      child: const Text('write'),
                    ),
                  );
                },
              ),
            ),
          );
          bridge.studioSaveGate = Completer<bool>();
          await tester.tap(find.byKey(const Key('open_write_take')));
          await tester.pumpAndSettle();
          await tester.enterText(
            find.byKey(const Key('stationery_title_field')),
            '切版中断词',
          );
          await tester.enterText(
            find.byKey(const Key('stationery_block_field_0')),
            '不要覆盖切版',
          );
          await tester.pumpAndSettle();
          final startsBefore = bridge.musicStartCalls.length;
          await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
          await tester.pump();
          final switched = await ctrl.selectTake(take1.takeId);
          expect(switched, isTrue);
          bridge.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.playing,
              segmentId: take1.segmentId,
              presetId: ctrl.station.id,
              positionMs: 1000,
              durationMs: 20000,
              seekableMs: 20000,
            ),
          );
          await tester.pump();
          expect(ctrl.state, MusicPlaybackState.playing);
          expect(ctrl.activeTake?.takeId, take1.takeId);
          bridge.studioSaveGate!.complete(true);
          await tester.pumpAndSettle();
          expect(bridge.musicStartCalls.length, startsBefore);
          expect(
            ctrl.lyricsNotebook
                .firstWhere((d) => d.title == '切版中断词')
                .inRadioPool,
            isFalse,
          );
        }

        // (3) Unrelated loadSessionHistory() while idle during delayed save must NOT
        // false-abort starting & atomically promoting the lyric.
        // (Note: catching a no-op stop() while already idle or remoteAction:stop during
        // combined waits awaits backend PR B's read-only operationGeneration in Wave 7F.)
        {
          final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
          final ctrl = MusicRadioController(
            bridge: bridge,
            channelWarmupDebounce: Duration.zero,
          );
          addTearDown(ctrl.dispose);
          await ctrl.activate();
          expect(ctrl.state, MusicPlaybackState.idle);

          final lang = AppLanguageController(AppLanguage.zh);
          late BuildContext rootCtx;
          final coordinator = InfinityFmFlowCoordinator(
            controller: ctrl,
            bridge: bridge,
            isMounted: () => true,
            getContext: () => rootCtx,
            getLanguageController: () => lang,
            showSnack: (_) {},
          );
          addTearDown(coordinator.dispose);
          await tester.pumpWidget(
            _app(
              lang: lang,
              home: Builder(
                builder: (ctx) {
                  rootCtx = ctx;
                  return Scaffold(
                    body: TextButton(
                      key: const Key('open_write_idle_history'),
                      onPressed: () =>
                          unawaited(coordinator.openWriteSongSheet()),
                      child: const Text('write'),
                    ),
                  );
                },
              ),
            ),
          );
          bridge.studioSaveGate = Completer<bool>();
          await tester.tap(find.byKey(const Key('open_write_idle_history')));
          await tester.pumpAndSettle();
          await tester.enterText(
            find.byKey(const Key('stationery_title_field')),
            '待机加载历史正常词',
          );
          await tester.enterText(
            find.byKey(const Key('stationery_block_field_0')),
            '不应被历史刷新误杀',
          );
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
          await tester.pump();
          await ctrl.loadSessionHistory();
          await ctrl.loadSessionHistory();
          bridge.studioSaveGate!.complete(true);
          await tester.pumpAndSettle();
          expect(bridge.musicStartCalls, isNotEmpty);
          expect(
            ctrl.lyricsNotebook
                .firstWhere((d) => d.title == '待机加载历史正常词')
                .inRadioPool,
            isTrue,
          );
        }
      },
    );

    testWidgets(
      'P1-2: Combined Tune edit aborts cleanly when user switches station and starts playback during delayed musicStop',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();
        final draft = (await ctrl.saveLyricDraft(
          title: '延迟停止测试词',
          rawLyrics: '[verse]\n测试停止竞态',
        ))!;
        await ctrl.togglePlayPause();
        final segPlaying = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: segPlaying,
            presetId: 'lofi_piano',
            positionMs: 1500,
            durationMs: 24000,
            seekableMs: 24000,
          ),
        );

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);
        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_tune_stop'),
                    onPressed: () => unawaited(coordinator.openTuneSheet()),
                    child: const Text('tune'),
                  ),
                );
              },
            ),
          ),
        );

        bridge.stopGate = Completer<void>();
        await tester.tap(find.byKey(const Key('open_tune_stop')));
        await tester.pumpAndSettle();
        // Change caption + lock private draft (combined edit triggers stop -> applyTune -> singLyricImmediately).
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'stale caption',
        );
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          draft.title,
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '新词段落',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();

        // While old stop is awaiting, user switches to city_pop and starts playing.
        await ctrl.selectStation('city_pop', startImmediately: true);
        final startsAfterSwitch = bridge.musicStartCalls.length;
        bridge.stopGate!.complete();
        await tester.pumpAndSettle();

        expect(ctrl.station.id, 'city_pop');
        expect(bridge.musicStartCalls.length, startsAfterSwitch);
        expect(ctrl.tune.customCaption, isNot('stale caption'));
      },
    );

    testWidgets(
      'P1-3: Unpromoted private draft remains locked & private on failure, then switching ONLY station in Tune promotes it on start success',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '私稿换台转正',
          rawLyrics: '[verse]\n雨落在钢琴上',
        ))!;
        bridge.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
        await ctrl.lockLyric(draft.id, startImmediately: true);
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(ctrl.pinnedLyricId, draft.id);
        expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isFalse);

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);
        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_tune_p13'),
                    onPressed: () => unawaited(coordinator.openTuneSheet()),
                    child: const Text('tune'),
                  ),
                );
              },
            ),
          ),
        );

        bridge.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
        await tester.tap(find.byKey(const Key('open_tune_p13')));
        await tester.pumpAndSettle();
        final ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        ruler.onSelectStation!(FmStation.byId('rainy_jazz'));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(ctrl.station.id, 'rainy_jazz');
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isTrue);

        // Second scenario: unpromoted private draft fails -> reopen Tune, keep same
        // station & lyric ID, rename ONLY the lyric title and tap Start Singing ->
        // succeeds and promotes atomically.
        final titleDraft = (await ctrl.saveLyricDraft(
          title: '旧标题私稿',
          rawLyrics: '[verse]\n夜色安静流淌',
        ))!;
        bridge.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
        await ctrl.lockLyric(titleDraft.id, startImmediately: true);
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(ctrl.pinnedLyricId, titleDraft.id);
        expect(ctrl.studio.lyricById(titleDraft.id)?.inRadioPool, isFalse);

        bridge.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
        await tester.tap(find.byKey(const Key('open_tune_p13')));
        await tester.pumpAndSettle();
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '新标题私稿',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();

        final updated = ctrl.studio.lyricById(titleDraft.id)!;
        expect(updated.title, '新标题私稿');
        expect(updated.inRadioPool, isTrue);
        expect(ctrl.station.id, 'rainy_jazz');
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
      },
    );

    testWidgets(
      'P2-4: External change during Tune stationery save does not poison a subsequent manual Generate tap',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);
        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_tune_p24'),
                    onPressed: () => unawaited(coordinator.openTuneSheet()),
                    child: const Text('tune'),
                  ),
                );
              },
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_p24')));
        await tester.pumpAndSettle();
        bridge.studioSaveGate = Completer<bool>();
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '草稿一次',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '先存为草稿',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pump();
        // Trigger external stop while idle during save-only.
        await ctrl.stop();
        bridge.studioSaveGate!.complete(true);
        await tester.pumpAndSettle();

        // Still in Tune sheet; user now manually taps Generate -> must apply!
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'manual apply caption',
        );
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.tune.customCaption, 'manual apply caption');
      },
    );

    testWidgets(
      'P2-5: Disabled InfinityFmControls excludes focus & nulls InkWell taps; poster import waits for awaitActivationReady',
      (tester) async {
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmControls(
                palette: MorandiPalette.slateMist,
                compact: false,
                enabled: false,
                viewState: InfinityFmViewState(
                  station: FmStation.defaultStations.first,
                  tune: const MusicTuneConfig(presetId: 'lofi_piano'),
                  state: MusicPlaybackState.idle,
                ),
                onTune: () {},
                onPrev: () {},
                onSkip: () {},
                onPlayPause: () {},
                onLibrary: () {},
              ),
            ),
          ),
        );
        final excludeFocus = tester.widget<ExcludeFocus>(
          find.descendant(
            of: find.byKey(const Key('music_controls_slot')),
            matching: find.byType(ExcludeFocus),
          ),
        );
        expect(excludeFocus.excluding, isTrue);
        final tuneInkWell = tester.widget<InkWell>(
          find.descendant(
            of: find.byKey(const Key('music_tune_btn')),
            matching: find.byType(InkWell),
          ),
        );
        expect(tuneInkWell.onTap, isNull);

        // Poster import waits for awaitActivationReady before loadStudio.
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final activationGate = Completer<bool>();
        var activationWaited = false;
        bridge.studioLoadGate = Completer<String?>();
        bridge.studioLoadGate!.complete(null);
        bridge.musicPickPosterResult = (
          ok: true,
          code: 'OK',
          tier: 1,
          rotationDeg: 0,
          payload: PunchPayload(
            paletteIndex: 1,
            frequencyMhz: 96.4,
            bpm: 90,
            seed: 42,
            isTrack: true,
            usesBuiltinCaption: false,
            builtinStationIdx: 255,
            stationName: 'Test FM',
            title: 'Test Track',
            caption: 'warm keys',
            lyrics: '',
          ).toMap(),
        );
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
          awaitActivationReady: () {
            activationWaited = true;
            return activationGate.future;
          },
        );
        addTearDown(coordinator.dispose);
        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return const Scaffold(body: SizedBox.shrink());
              },
            ),
          ),
        );
        final importFuture = coordinator.importPoster();
        await tester.pump();
        expect(activationWaited, isTrue);
        expect(find.byKey(const Key('radio_import_play_now_btn')), findsNothing);
        activationGate.complete(true);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_import_play_now_btn')), findsOneWidget);
        Navigator.of(rootCtx).pop();
        await importFuture;

        // Switching to TTS / leaving FM while awaiting activation cancels import cleanly.
        final abortGate = Completer<bool>();
        final abortCoordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
          awaitActivationReady: () => abortGate.future,
        );
        addTearDown(abortCoordinator.dispose);
        final startsBeforeAbort = bridge.musicStartCalls.length;
        final abortedImport = abortCoordinator.importPoster();
        await tester.pump();
        abortGate.complete(false);
        await tester.pumpAndSettle();
        await abortedImport;
        expect(find.byKey(const Key('radio_import_play_now_btn')), findsNothing);
        expect(bridge.musicStartCalls.length, startsBeforeAbort);
      },
    );

    testWidgets(
      'P2-6: Switching generating -> generating (new segmentId without idle) resets cold tuning progress cleanly with no Skip link',
      (tester) async {
        final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
        final lang = AppLanguageController(AppLanguage.zh);

        await tester.pumpWidget(
          _app(lang: lang, home: BraunVoiceHome(bridge: bridge)),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('fm_onboarding_load_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 20));
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);

        // Directly open Tune sheet and switch station while still generating (no idle!).
        await tester.tap(find.byKey(const Key('music_tune_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        final ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        ruler.onSelectStation!(FmStation.byId('city_pop'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));

        expect(bridge.musicStartCalls.length, 2);
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'P2-7: PaletteTransitionScope preserves child State identity across instant false <-> true toggles',
      (tester) async {
        const probeKey = ValueKey<String>('palette_state_probe');
        await tester.pumpWidget(
          _app(
            home: PaletteTransitionScope(
              fromPalette: MorandiPalette.slateMist,
              targetPalette: MorandiPalette.dustyRose,
              epoch: 'e_id_1',
              instant: false,
              builder: (_, _) => const _StatefulProbe(key: probeKey),
            ),
          ),
        );
        final stateBefore = tester.state<_StatefulProbeState>(
          find.byKey(probeKey),
        );

        await tester.pumpWidget(
          _app(
            home: PaletteTransitionScope(
              fromPalette: MorandiPalette.slateMist,
              targetPalette: MorandiPalette.dustyRose,
              epoch: 'e_id_1',
              instant: true,
              builder: (_, _) => const _StatefulProbe(key: probeKey),
            ),
          ),
        );
        final stateDuringInstant = tester.state<_StatefulProbeState>(
          find.byKey(probeKey),
        );
        expect(identical(stateBefore, stateDuringInstant), isTrue);

        await tester.pumpWidget(
          _app(
            home: PaletteTransitionScope(
              fromPalette: MorandiPalette.dustyRose,
              targetPalette: MorandiPalette.sageAsh,
              epoch: 'e_id_2',
              instant: false,
              builder: (_, _) => const _StatefulProbe(key: probeKey),
            ),
          ),
        );
        final stateAfter = tester.state<_StatefulProbeState>(
          find.byKey(probeKey),
        );
        expect(identical(stateBefore, stateAfter), isTrue);
      },
    );

    testWidgets(
      'R3/P2-5: Real BraunVoiceHome cancels poster import when switching music A->B or A->TTS while activation is pending',
      (tester) async {
        final posterPayload = PunchPayload(
          paletteIndex: 1,
          frequencyMhz: 96.4,
          bpm: 90,
          seed: 42,
          isTrack: true,
          usesBuiltinCaption: false,
          builtinStationIdx: 255,
          stationName: 'Test FM',
          title: 'Test Track',
          caption: 'warm keys',
          lyrics: '',
        ).toMap();

        Future<void> runCase(EngineStatus nextEngine, String label) async {
          final bridge = _DelayedActivationBridge(engineStatus: _musicReady());
          bridge.studioLoadGate = Completer<String?>();
          bridge.musicPickPosterResult = (
            ok: true,
            code: 'OK',
            tier: 1,
            rotationDeg: 0,
            payload: posterPayload,
          );
          final lang = AppLanguageController(AppLanguage.zh);
          await tester.pumpWidget(
            _app(
              lang: lang,
              home: BraunVoiceHome(key: ValueKey(label), bridge: bridge),
            ),
          );
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 20));

          // Launch poster import from Settings while Music A activation is still pending.
          await tester.tap(find.byKey(const Key('system_settings_btn')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('settings_import_poster_row')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 20));
          expect(
            find.byKey(const Key('radio_import_play_now_btn')),
            findsNothing,
          );

          // Hot-switch engine (A -> B or A -> TTS) via Settings -> Models -> Back while pending.
          bridge.setEngineStatus(nextEngine);
          await tester.tap(find.byKey(const Key('system_settings_btn')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('settings_models_row')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('model_selection_back_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 40));

          // Release the original activation gate.
          bridge.studioLoadGate!.complete(null);
          await tester.pumpAndSettle();

          expect(
            find.byKey(const Key('radio_import_play_now_btn')),
            findsNothing,
            reason: label,
          );
          expect(bridge.musicStartCalls, isEmpty, reason: label);
        }

        await runCase(
          const EngineStatus(
            ready: true,
            modality: 'music',
            engineGeneration: 2,
            modelName: 'ace_pro.qtts',
            modelSourceKey: 'bbpack:ace-pro-v79:2',
            htpActive: true,
          ),
          'music_A_to_B',
        );
        await runCase(
          const EngineStatus(
            ready: true,
            modality: 'tts',
            engineGeneration: 2,
            modelName: 'voxcpm.qtts',
            modelSourceKey: 'bbpack:voxcpm:2',
            htpActive: true,
          ),
          'music_A_to_TTS',
        );
      },
    );
  });
}
