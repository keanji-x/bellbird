import 'dart:async';
import 'dart:math' as math;

import 'package:bellbird/core/design/braun_script_stage.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/l10n/app_localizations.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

double _relativeLuminance(Color c) {
  double ch(double v) =>
      v <= 0.03928 ? v / 12.92 : math.pow((v + 0.055) / 1.055, 2.4).toDouble();
  return 0.2126 * ch(c.r) + 0.7152 * ch(c.g) + 0.0722 * ch(c.b);
}

double _contrastRatio(Color fg, Color bg) {
  final l1 = _relativeLuminance(fg);
  final l2 = _relativeLuminance(bg);
  final lighter = math.max(l1, l2);
  final darker = math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

Color _compositeOver(Color fg, Color bg) => Color.alphaBlend(fg, bg);

EngineStatus _musicReady() => const EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

MusicCachedTrack _cachedTrack({
  required String id,
  required String presetId,
  required String title,
  required int seed,
  String? lyricId,
  int? lyricRevision,
  bool isVocal = false,
  int durationMs = 30000,
}) => MusicCachedTrack(
  id: id,
  title: title,
  presetId: presetId,
  seed: seed,
  caption: 'test caption',
  durationMs: durationMs,
  sizeBytes: 2048,
  createdAtMs: 1000,
  lyricId: lyricId,
  lyricRevision: lyricRevision,
  isVocal: isVocal,
);

Widget _app({
  required Widget home,
  Locale locale = const Locale('zh', 'CN'),
  double textScale = 1.0,
}) => MaterialApp(
  locale: locale,
  localizationsDelegates: AppLocalizations.localizationsDelegates,
  supportedLocales: AppLocalizations.supportedLocales,
  builder: (context, child) => MediaQuery(
    data: MediaQuery.of(context).copyWith(
      textScaler: TextScaler.linear(textScale),
    ),
    child: child!,
  ),
  home: home,
);

Widget _workspaceHost(MusicRadioController ctrl) => ListenableBuilder(
  listenable: ctrl,
  builder: (context, _) {
    final ws = InfinityFmWorkspace(
      controller: ctrl,
      onOpenTune: () {},
      onOpenLibrary: () {},
      onOpenBandDirectory: () {},
      onSaveFavorite: () {},
    );
    return Scaffold(body: ws.buildCanvas(context, ctrl.palette));
  },
);

const String _fullTrainLyrics =
    '[verse]\n'
    '末班车开过微凉的长街\n'
    '车窗里亮起淡淡的月色\n'
    '站台的风吹散了昨夜\n'
    '\n'
    '[chorus]\n'
    '晚风穿过旧街角亮起的窗\n'
    '把整座城市的喧嚣轻轻放凉\n'
    '耳机里留住这一刻温柔的微光\n'
    '\n'
    '[outro]\n'
    '直到清晨第一缕光照进窗台\n'
    '我们再把旋律轻轻重来';

const String _longEnglishLyrics =
    '[verse]\n'
    'Midnight train rolling down the quiet lane\n'
    'Raindrops tracing ribbons on the window pane\n'
    'City lights fading softly into blue\n'
    '\n'
    '[chorus]\n'
    'Hold this moment in the rhythm of the rails\n'
    'Every whispered promise drifting through the gales\n'
    'Stay until the morning paints the sky again\n'
    '\n'
    '[bridge]\n'
    'Somewhere past the bridge the river turns to gold\n'
    'Stories left unspoken slowly start to unfold\n'
    '\n'
    '[outro]\n'
    'Let the station echo fade into the night\n'
    'Waiting for the sunrise warm and bright';

void main() {
  group('Wave 8E lyrics stage header and bare 22px lock icon', () {
    testWidgets(
      'renders clean Chinese & English titles with zero guillemets, inline tabular #N, hairline, and zero section subtitles',
      (tester) async {
        final station = FmStation.byId('indie_vocal');

        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: const MusicTuneConfig(
                    presetId: 'indie_vocal',
                    customLyrics: _fullTrainLyrics,
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 0,
                  durationMs: 32000,
                  seekableMs: 32000,
                  isLockedOneShot: true,
                ),
                pinnedLyricTitle: '末班车',
                pinnedTakeIndex: 2,
                onToggleLyricLock: (_) {},
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );

        expect(find.byKey(const Key('music_lyric_header')), findsOneWidget);
        expect(find.byKey(const Key('music_lyric_header_hairline')), findsNothing);
        expect(find.text('末班车'), findsOneWidget);
        expect(find.text('#2'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(find.textContaining('》'), findsNothing);
        expect(find.textContaining('主歌'), findsNothing);
        expect(find.textContaining('副歌'), findsNothing);
        expect(find.textContaining('轻吟民谣'), findsNothing);

        final takeText = tester.widget<Text>(
          find.byKey(const Key('music_lyric_take_index_text')),
        );
        expect(
          takeText.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );

        // User-supplied outer guillemets are stripped cleanly too.
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: const MusicTuneConfig(
                    presetId: 'indie_vocal',
                    customLyrics: _fullTrainLyrics,
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 0,
                  durationMs: 32000,
                  seekableMs: 32000,
                  isLockedOneShot: true,
                ),
                pinnedLyricTitle: '《末班车》',
                onToggleLyricLock: (_) {},
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        expect(find.text('末班车'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(find.textContaining('》'), findsNothing);

        // English title renders cleanly without guillemets as well.
        await tester.pumpWidget(
          _app(
            locale: const Locale('en', 'US'),
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: const MusicTuneConfig(
                    presetId: 'indie_vocal',
                    customLyrics: _longEnglishLyrics,
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 0,
                  durationMs: 40000,
                  seekableMs: 40000,
                  isLockedOneShot: false,
                ),
                pinnedLyricTitle: 'Midnight Train',
                onToggleLyricLock: (_) {},
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );

        expect(find.text('Midnight Train'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(find.textContaining('Verse'), findsNothing);
        expect(find.textContaining('Chorus'), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'bare 22px lock/lockOpen icon shows only on lockable vocal tracks with zero circle background and localized semantics',
      (tester) async {
        final station = FmStation.byId('lofi_piano');
        final semanticsHandle = tester.ensureSemantics();
        try {
          // 1. Pure instrumental track: zero header and zero lock icon.
          await tester.pumpWidget(
            _app(
              home: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: InfinityFmViewState(
                    station: station,
                    tune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    state: MusicPlaybackState.playing,
                    positionMs: 5000,
                    durationMs: 28000,
                    seekableMs: 28000,
                  ),
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          );
          expect(find.byKey(const Key('music_lyric_lock_btn')), findsNothing);
          expect(find.byKey(const Key('music_lyric_header')), findsNothing);

          // 2. Vocal track across 4 locales in locked & unlocked states.
          final expectedLabels = <Locale, ({String lock, String unlock})>{
            const Locale('zh', 'CN'): (lock: '锁定此曲', unlock: '解锁回自由电台'),
            const Locale('en', 'US'): (
              lock: 'Lock this song',
              unlock: 'Unlock to radio',
            ),
            const Locale('es', 'ES'): (
              lock: 'Fijar esta canción',
              unlock: 'Desbloquear a radio',
            ),
            const Locale('th', 'TH'): (
              lock: 'ล็อกเพลงนี้',
              unlock: 'ปลดล็อกกลับเป็นวิทยุอิสระ',
            ),
          };

          for (final entry in expectedLabels.entries) {
            for (final locked in [true, false]) {
              await tester.pumpWidget(
                _app(
                  locale: entry.key,
                  home: Scaffold(
                    body: InfinityFmCanvas(
                      palette: station.palette,
                      viewState: InfinityFmViewState(
                        station: station,
                        tune: const MusicTuneConfig(
                          presetId: 'lofi_piano',
                          customLyrics: _fullTrainLyrics,
                        ),
                        state: MusicPlaybackState.playing,
                        positionMs: 2000,
                        durationMs: 30000,
                        seekableMs: 30000,
                        isLockedOneShot: locked,
                      ),
                      pinnedLyricTitle: '末班车',
                      isLyricLocked: locked,
                      onToggleLyricLock: (_) {},
                      onOpenTune: () {},
                      onFavorite: () {},
                    ),
                  ),
                ),
              );

              final btn = find.byKey(const Key('music_lyric_lock_btn'));
              expect(btn, findsOneWidget);
              expect(tester.getSize(btn), const Size(48, 44));
              expect(
                find.descendant(of: btn, matching: find.byType(DecoratedBox)),
                findsNothing,
              );
              expect(
                find.descendant(of: btn, matching: find.byType(Container)),
                findsNothing,
              );

              final icon = tester.widget<PlayerIcon>(
                find.descendant(of: btn, matching: find.byType(PlayerIcon)),
              );
              expect(icon.size, 22);
              expect(
                icon.symbol,
                locked ? PlayerSymbol.lock : PlayerSymbol.lockOpen,
              );
              expect(
                icon.color,
                locked ? station.palette.ink : station.palette.iconMuted,
              );
              expect(
                tester.getSemantics(btn).label,
                locked ? entry.value.unlock : entry.value.lock,
              );
            }
          }
        } finally {
          semanticsHandle.dispose();
        }
      },
    );
  });

  group('Wave 8E in-place non-interrupting lock/unlock toggle', () {
    testWidgets(
      'tapping lock icon toggles locked -> unlocked -> locked with ZERO musicStart/musicStop, preserves lyrics, and governs next skip',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '末班车',
          rawLyrics: _fullTrainLyrics,
        ))!;

        await ctrl.lockLyric(draft.id, startImmediately: true);
        final seg1 = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            segmentId: seg1,
            presetId: ctrl.station.id,
            seed: ctrl.currentSeed,
            positionMs: 4000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
          ),
        );
        await tester.pumpWidget(_app(home: _workspaceHost(ctrl)));
        await tester.pumpAndSettle();

        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(find.text('末班车'), findsOneWidget);
        expect(find.text('末班车开过微凉的长街'), findsOneWidget);
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lock,
          ),
          findsOneWidget,
        );

        final startsBefore = bridge.musicStartCalls.length;
        final stopsBefore = bridge.musicStopCount;
        final rendersBefore = bridge.musicRenderToCacheCalls.length;

        // 1. Unlock in-place -> free radio continuation, ZERO interruption, lyrics stay visible.
        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.continuousRadioActive, isTrue);
        expect(ctrl.tune.activeLyricId, isNull);
        expect(bridge.musicStartCalls.length, startsBefore);
        expect(bridge.musicStopCount, stopsBefore);
        expect(ctrl.activeTrackLyrics, isNotNull);
        expect(ctrl.activeTrackLyrics, contains('末班车开过微凉的长街'));
        expect(find.text('末班车'), findsOneWidget);
        expect(find.text('末班车开过微凉的长街'), findsOneWidget);
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lockOpen,
          ),
          findsOneWidget,
        );
        // Background free-radio queue was allowed to resume since npuReleased == true.
        expect(
          bridge.musicRenderToCacheCalls.length,
          greaterThan(rendersBefore),
        );

        // Simulate a staged free-radio track arriving while unlocked.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 8000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
            stagedReplayReady: true,
            stagedReplayState: 'ready',
            stagedReplayGen: 1,
            stagedReplayTrackId: 'cached_free_radio_1',
            stagedReplaySource: 'cached',
          ),
        );
        await tester.pump();
        expect(ctrl.stagedReplayReady, isTrue);

        // 2. Re-lock in-place -> cancels bg queue, clears staged replay, ZERO interruption.
        final cancelsBefore = bridge.musicCancelBackgroundJobCalls.length;
        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(ctrl.pinnedLyricId, draft.id);
        expect(ctrl.continuousRadioActive, isFalse);
        expect(ctrl.stagedReplayReady, isFalse);
        expect(bridge.musicStartCalls.length, startsBefore);
        expect(bridge.musicStopCount, stopsBefore);
        expect(
          bridge.musicCancelBackgroundJobCalls.length,
          greaterThan(cancelsBefore),
        );
        expect(
          bridge.musicStageLocalNextCalls.last.id,
          isEmpty,
        );
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lock,
          ),
          findsOneWidget,
        );

        // 3. Pressing Skip after re-locking rerolls the locked lyric (does NOT crossfade to stale radio track).
        final crossfadesBefore = bridge.musicCrossfadeCount;
        await ctrl.skipNext();
        expect(bridge.musicCrossfadeCount, crossfadesBefore);
        expect(bridge.musicStartCalls.length, startsBefore + 1);
        expect(bridge.musicStartLyricIds.last, draft.id);
      },
    );

    testWidgets(
      'unlocked radio track with cached lyric draft shows lockOpen icon and skips radio when unlocked',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '海边来信',
          rawLyrics: LyricDraft.builtInSamples[1].rawLyrics,
        ))!;

        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cachedTrack(
              id: 'cached_vocal_1',
              presetId: ctrl.station.id,
              title: '海边来信',
              seed: 77,
              lyricId: draft.id,
              lyricRevision: draft.revision,
              isVocal: true,
            ),
          ],
        );
        await ctrl.loadSessionHistory();
        await ctrl.playCachedTrack('cached_vocal_1', resumeRadioAfter: true);
        await tester.pumpWidget(_app(home: _workspaceHost(ctrl)));
        await tester.pumpAndSettle();

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(find.text('海边来信'), findsOneWidget);
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lockOpen,
          ),
          findsOneWidget,
        );
      },
    );
  });

  group('Wave 8E full lyrics from line 1, progress focus & manual scroll', () {
    testWidgets(
      'renders all lines from verse line 1, advances focal highlight monotonically, respects manual drag, and resets on track change',
      (tester) async {
        final station = FmStation.byId('indie_vocal');

        InfinityFmViewState makeState({
          required String segId,
          required int posMs,
          int durMs = 40000,
          MusicPlaybackState state = MusicPlaybackState.playing,
        }) => InfinityFmViewState(
          station: station,
          tune: const MusicTuneConfig(
            presetId: 'indie_vocal',
            customLyrics: _fullTrainLyrics,
          ),
          state: state,
          segmentId: segId,
          positionMs: posMs,
          durationMs: durMs,
          seekableMs: durMs,
        );

        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 390,
              height: 520,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeState(segId: 'seg_a', posMs: 0),
                  pinnedLyricTitle: '末班车',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Line 1 is present and is the hero focal line at positionMs == 0.
        expect(find.text('末班车开过微凉的长街'), findsOneWidget);
        expect(find.text('车窗里亮起淡淡的月色'), findsOneWidget);
        expect(find.text('晚风穿过旧街角亮起的窗'), findsOneWidget);
        expect(find.text('直到清晨第一缕光照进窗台'), findsOneWidget);
        expect(find.text('我们再把旋律轻轻重来'), findsOneWidget);

        BraunScriptStage stage = tester.widget(find.byType(BraunScriptStage));
        expect(stage.heroLines, ['末班车开过微凉的长街']);
        expect(stage.prevLines, isEmpty);
        expect(stage.nextLines, hasLength(7));

        // Advance mid-song into chorus -> hero advances monotonically.
        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 390,
              height: 520,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeState(segId: 'seg_a', posMs: 22000),
                  pinnedLyricTitle: '末班车',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        stage = tester.widget(find.byType(BraunScriptStage));
        expect(stage.heroLines.first, isNot('末班车开过微凉的长街'));
        expect(stage.prevLines, contains('末班车开过微凉的长街'));

        // Switch to longer English lyrics in a constrained viewport so it scrolls.
        InfinityFmViewState makeLongState({
          required String segId,
          required int posMs,
        }) => InfinityFmViewState(
          station: station,
          tune: const MusicTuneConfig(
            presetId: 'indie_vocal',
            customLyrics: _longEnglishLyrics,
          ),
          state: MusicPlaybackState.playing,
          segmentId: segId,
          positionMs: posMs,
          durationMs: 60000,
          seekableMs: 60000,
        );

        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 360,
              height: 360,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeLongState(segId: 'seg_b', posMs: 0),
                  pinnedLyricTitle: 'Midnight Train',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final lyricsScrollFinder = find.descendant(
          of: find.byKey(const Key('music_lyrics_preview')),
          matching: find.byType(Scrollable),
        );
        final scrollState = tester.state<ScrollableState>(lyricsScrollFinder);
        expect(scrollState.position.maxScrollExtent, greaterThan(0));
        expect(scrollState.position.pixels, 0.0);

        // User manually drags down to read later lines -> holds offset against auto-scroll.
        await tester.drag(
          find.byKey(const Key('music_lyrics_preview')),
          const Offset(0, -180),
        );
        await tester.pumpAndSettle();
        final draggedOffset = scrollState.position.pixels;
        expect(draggedOffset, greaterThan(0));

        // Progress advances while user hold is active -> must NOT snap scroll away.
        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 360,
              height: 360,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeLongState(segId: 'seg_b', posMs: 25000),
                  pinnedLyricTitle: 'Midnight Train',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(scrollState.position.pixels, closeTo(draggedOffset, 1.0));

        // Track change resets scroll back to top (0.0) and highlights line 0.
        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 360,
              height: 360,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeLongState(segId: 'seg_c', posMs: 0),
                  pinnedLyricTitle: 'Midnight Train',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(scrollState.position.pixels, 0.0);
        stage = tester.widget(find.byType(BraunScriptStage));
        expect(
          stage.heroLines,
          ['Midnight train rolling down the quiet lane'],
        );
      },
    );

    testWidgets(
      '0.0px vertical alignment matches VoiceHeader left title inset (18dp) and right gear center (W-28dp)',
      (tester) async {
        const screenWidth = 390.0;
        tester.view.physicalSize = const Size(screenWidth * 2, 760 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final station = FmStation.byId('indie_vocal');
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: Column(
                children: [
                  VoiceHeader(
                    palette: station.palette,
                    voice: VoiceItem(
                      voiceId: 'v1',
                      rawDisplayName: '轻吟民谣',
                      title: '轻吟民谣',
                      genre: 'Vocal',
                      languageTag: 'zh-CN',
                      previewText: '',
                      palette: station.palette,
                    ),
                    htpActive: true,
                    compact: false,
                    playing: true,
                    amplitude: 0.4,
                    isMusic: true,
                    titleOverride: '轻吟民谣',
                    eyebrowSuffix: 'FM 107.4',
                    onSelect: () {},
                    onFavorite: () {},
                    onShare: () {},
                    onSettings: () {},
                  ),
                  Expanded(
                    child: InfinityFmCanvas(
                      palette: station.palette,
                      viewState: InfinityFmViewState(
                        station: station,
                        tune: const MusicTuneConfig(
                          presetId: 'indie_vocal',
                          customLyrics: _fullTrainLyrics,
                        ),
                        state: MusicPlaybackState.playing,
                        positionMs: 0,
                        durationMs: 32000,
                        seekableMs: 32000,
                        isLockedOneShot: true,
                      ),
                      pinnedLyricTitle: '末班车',
                      onToggleLyricLock: (_) {},
                      onOpenTune: () {},
                      onFavorite: () {},
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final gearFinder = find.byWidgetPredicate(
          (w) => w is PlayerIcon && w.symbol == PlayerSymbol.settings,
        );
        final lockBtnFinder = find.byKey(const Key('music_lyric_lock_btn'));
        final titleRect = tester.getRect(
          find.byKey(const Key('music_lyric_title_text')),
        );
        final firstLineRect = tester.getRect(find.text('末班车开过微凉的长街'));
        final lockRect = tester.getRect(lockBtnFinder);
        final gearCenter = tester.getCenter(gearFinder);

        expect(titleRect.left, closeTo(18.0, 0.01));
        expect(firstLineRect.left, closeTo(18.0, 0.01));
        expect(lockRect.right, closeTo(screenWidth - 6.0, 0.01));
        expect(lockRect.center.dx, closeTo(gearCenter.dx, 0.01));
      },
    );

    testWidgets(
      'P2-3: tag-only instrumental text hides lyrics stage and lock icon',
      (tester) async {
        final station = FmStation.byId('lofi_piano');
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: const MusicTuneConfig(
                    presetId: 'lofi_piano',
                    customLyrics: '[intro]\n[instrumental]\n',
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 4000,
                  durationMs: 28000,
                  seekableMs: 28000,
                ),
                pinnedLyricTitle: '纯器乐',
                onToggleLyricLock: (_) {},
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('music_lyrics_preview')), findsNothing);
        expect(find.byKey(const Key('music_lyric_lock_btn')), findsNothing);
        expect(find.byKey(const Key('music_lyric_header')), findsNothing);
      },
    );

    test('P2-4: 8x3 WCAG AA contrast for prevLineAlpha (0.72) and monochrome lock icons', () {
      for (final pal in MorandiPalette.allPalettes) {
        for (final bg in [pal.surfaceTop, pal.surfaceMid, pal.surfaceBottom]) {
          final prevColor = _compositeOver(pal.ink.withValues(alpha: 0.72), bg);
          expect(
            _contrastRatio(prevColor, bg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key} prevLineAlpha=0.72 over $bg',
          );
          expect(
            _contrastRatio(pal.ink, bg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key} locked icon (pal.ink) over $bg',
          );
          expect(
            _contrastRatio(pal.iconMuted, bg),
            greaterThanOrEqualTo(3.0),
            reason: '${pal.key} unlocked icon (pal.iconMuted) over $bg',
          );
        }
      }
    });

    testWidgets(
      'P1-1: unlocking while generating retains continuous radio intent into playing and EOF',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '末班车',
          rawLyrics: _fullTrainLyrics,
        ))!;
        await ctrl.lockLyric(draft.id, startImmediately: true);
        final seg1 = ctrl.segmentId;
        expect(ctrl.state, MusicPlaybackState.generating);

        await ctrl.setCurrentLyricLockInPlace(false);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.continuousRadioActive, isTrue);

        // Generating transitions to playing with npuReleased -> triggers bg free-radio prebuffer!
        final rendersBefore = bridge.musicRenderToCacheCalls.length;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            segmentId: seg1,
            presetId: ctrl.station.id,
            seed: ctrl.currentSeed,
            positionMs: 2000,
            durationMs: 30000,
            seekableMs: 30000,
            npuReleased: true,
          ),
        );
        await tester.pump();
        expect(ctrl.continuousRadioActive, isTrue);
        expect(
          bridge.musicRenderToCacheCalls.length,
          greaterThan(rendersBefore),
        );
      },
    );

    testWidgets(
      'P1-2: pause and resume on unlocked cached/favorite track preserves continuousRadioActive',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '夜色',
          rawLyrics: _fullTrainLyrics,
        ))!;
        bridge.musicFavorites = [
          MusicFavorite(
            id: 'fav_1',
            title: '夜色',
            presetId: ctrl.station.id,
            seed: 55,
            bpm: 92,
            caption: 'warm piano',
            durationMs: 30000,
            sizeBytes: 2048,
            createdAtMs: 1000,
            lyricId: draft.id,
            isVocal: true,
          ),
        ];
        await ctrl.loadFavorites();
        await ctrl.playFavorite('fav_1', resumeRadioAfter: false);
        await ctrl.setCurrentLyricLockInPlace(true);
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);

        // Unlock favorite in-place -> pause -> resume -> continuousRadioActive stays true!
        await ctrl.setCurrentLyricLockInPlace(false);
        expect(ctrl.continuousRadioActive, isTrue);

        // Native snapshot with activeContinuousRadio: false must not kill unlocked intent.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'fav_1',
            presetId: ctrl.station.id,
            positionMs: 4000,
            durationMs: 30000,
            seekableMs: 30000,
            activeContinuousRadio: false,
          ),
        );
        await tester.pump();
        await ctrl.togglePlayPause(); // pause
        expect(ctrl.isPaused, isTrue);
        await ctrl.togglePlayPause(); // resume
        expect(ctrl.isPlaying, isTrue);
        expect(ctrl.continuousRadioActive, isTrue);

        // Repeat via playOrToggleFavorite pause -> resume path.
        await ctrl.playOrToggleFavorite('fav_1');
        expect(ctrl.isPaused, isTrue);
        await ctrl.playOrToggleFavorite('fav_1');
        expect(ctrl.isPlaying, isTrue);
        expect(ctrl.continuousRadioActive, isTrue);
      },
    );

    testWidgets(
      'P1-3: pressing Next while replay loads then re-locking never triggers late crossfade handoff',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '末班车',
          rawLyrics: _fullTrainLyrics,
        ))!;
        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cachedTrack(
              id: 'cached_radio_late',
              presetId: ctrl.station.id,
              title: '自由电台曲',
              seed: 88,
              isVocal: false,
            ),
          ],
        );
        await ctrl.loadSessionHistory();

        await ctrl.lockLyric(draft.id, startImmediately: true);
        final seg1 = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            segmentId: seg1,
            presetId: ctrl.station.id,
            seed: ctrl.currentSeed,
            positionMs: 5000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
          ),
        );
        await tester.pump();

        // Unlock -> scheduleNextForCurrentTurn stages cached_radio_late (replay.loading == true).
        await ctrl.setCurrentLyricLockInPlace(false);
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 6000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
          ),
        );
        await tester.pump();
        expect(ctrl.stagedReplayLoading, isTrue);

        // Pressing Next while replay loads arms pendingSkip (does NOT start a new segment).
        await ctrl.skipNext();
        expect(ctrl.segmentId, seg1);

        // Re-lock BEFORE replay finishes loading.
        await ctrl.setCurrentLyricLockInPlace(true);
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        final crossfadesBefore = bridge.musicCrossfadeCount;

        // Late replay-ready event arrives -> MUST NOT crossfade!
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 7000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
            stagedReplayReady: true,
            stagedReplayState: 'ready',
            stagedReplayGen: 2,
            stagedReplayTrackId: 'cached_radio_late',
            stagedReplaySource: 'cached',
          ),
        );
        await tester.pump();
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(bridge.musicCrossfadeCount, crossfadesBefore);
      },
    );

    testWidgets(
      'P1-4 & P2-2: editing or deleting playing locked lyric preserves frozen title and continues free radio',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '《末班车》',
          rawLyrics: _fullTrainLyrics,
        ))!;
        await ctrl.lockLyric(draft.id, startImmediately: true);
        final seg1 = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            segmentId: seg1,
            presetId: ctrl.station.id,
            seed: ctrl.currentSeed,
            positionMs: 4000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
          ),
        );
        await tester.pumpWidget(_app(home: _workspaceHost(ctrl)));
        await tester.pumpAndSettle();
        expect(find.text('末班车'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);

        // Editing draft title must NOT mutate the playing take's frozen title.
        await ctrl.saveLyricDraft(
          id: draft.id,
          title: '改名后的歌',
          rawLyrics: _fullTrainLyrics,
        );
        await tester.pumpAndSettle();
        expect(find.text('末班车'), findsOneWidget);
        expect(find.text('改名后的歌'), findsNothing);

        // Deleting playing locked lyric unlocks in-place, keeps title/lyrics, enables free radio.
        final stopsBefore = bridge.musicStopCount;
        await ctrl.deleteLyricDraft(draft.id);
        await tester.pumpAndSettle();
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.continuousRadioActive, isTrue);
        expect(bridge.musicStopCount, stopsBefore);
        expect(find.text('末班车'), findsOneWidget);
        expect(find.text('末班车开过微凉的长街'), findsOneWidget);
      },
    );

    testWidgets(
      'P2-1: seeking while paused then resuming scrolls straight to the active line',
      (tester) async {
        final station = FmStation.byId('indie_vocal');

        InfinityFmViewState makeLongState({
          required int posMs,
          required MusicPlaybackState state,
        }) => InfinityFmViewState(
          station: station,
          tune: const MusicTuneConfig(
            presetId: 'indie_vocal',
            customLyrics: _longEnglishLyrics,
          ),
          state: state,
          segmentId: 'seg_pause_seek',
          positionMs: posMs,
          durationMs: 60000,
          seekableMs: 60000,
        );

        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 360,
              height: 360,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeLongState(
                    posMs: 0,
                    state: MusicPlaybackState.paused,
                  ),
                  pinnedLyricTitle: 'Midnight Train',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Seek near end while still paused -> must not poison _lastAutoScrolledLineIndex.
        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 360,
              height: 360,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeLongState(
                    posMs: 56000,
                    state: MusicPlaybackState.paused,
                  ),
                  pinnedLyricTitle: 'Midnight Train',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final lyricsScrollFinder = find.descendant(
          of: find.byKey(const Key('music_lyrics_preview')),
          matching: find.byType(Scrollable),
        );
        final scrollState = tester.state<ScrollableState>(lyricsScrollFinder);
        expect(scrollState.position.pixels, 0.0);

        // Resume playback at the same seeked position -> MUST scroll down!
        await tester.pumpWidget(
          _app(
            home: SizedBox(
              width: 360,
              height: 360,
              child: Scaffold(
                body: InfinityFmCanvas(
                  palette: station.palette,
                  viewState: makeLongState(
                    posMs: 56000,
                    state: MusicPlaybackState.playing,
                  ),
                  pinnedLyricTitle: 'Midnight Train',
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(scrollState.position.pixels, greaterThan(0.0));
      },
    );

    testWidgets(
      'R2 P1-1 & P1-3: setCurrentLyricLockInPlace(true) keeps opGen intact so NOT_FOUND surfaces, and late prebuffer stays rejected even after unlock',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '末班车',
          rawLyrics: _fullTrainLyrics,
        ))!;
        bridge.musicFavorites = [
          MusicFavorite(
            id: 'fav_missing',
            title: '末班车',
            presetId: ctrl.station.id,
            seed: 91,
            bpm: 92,
            caption: 'warm piano',
            durationMs: 30000,
            sizeBytes: 2048,
            createdAtMs: 1000,
            lyricId: draft.id,
            isVocal: true,
          ),
        ];
        await ctrl.loadFavorites();

        final gate = Completer<({bool ok, String code})>();
        bridge.musicPlayFavoriteGate = gate;
        final playFut = ctrl.playFavorite('fav_missing');
        await tester.pump();
        final opGenBefore = ctrl.operationGeneration;

        await ctrl.setCurrentLyricLockInPlace(true);
        expect(ctrl.operationGeneration, opGenBefore);

        // In-flight NOT_FOUND must NOT be swallowed by locking in place.
        gate.complete((ok: false, code: 'NOT_FOUND'));
        final ok = await playFut;
        expect(ok, isFalse);
        expect(ctrl.state, MusicPlaybackState.error);
        expect(ctrl.errorMessage, 'NOT_FOUND');

        // Stale pre-lock replay event rejected while locked AND after unlocking!
        bridge.musicPlayFavoriteGate = null;
        await ctrl.lockLyric(draft.id, startImmediately: true);
        final seg1 = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 4000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
          ),
        );
        await tester.pump();

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 5000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
            stagedReplayReady: true,
            stagedReplayState: 'ready',
            stagedReplayGen: 7,
            stagedReplayTrackId: 'cached_stale_r2',
            stagedReplaySource: 'cached',
          ),
        );
        await tester.pump();
        expect(ctrl.stagedReplayReady, isFalse);

        // Unlock again and replay duplicate late event -> MUST stay rejected!
        await ctrl.setCurrentLyricLockInPlace(false);
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 6000,
            durationMs: 32000,
            seekableMs: 32000,
            npuReleased: true,
            stagedReplayReady: true,
            stagedReplayState: 'ready',
            stagedReplayGen: 7,
            stagedReplayTrackId: 'cached_stale_r2',
            stagedReplaySource: 'cached',
          ),
        );
        await tester.pump();
        expect(ctrl.stagedReplayReady, isFalse);
      },
    );

    testWidgets(
      'R2 P1-2 & P2-1: deleting favorite track lyric freezes both title & lyrics, and re-locking keeps existing frozen title',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '海边来信',
          rawLyrics: _fullTrainLyrics,
        ))!;
        bridge.musicFavorites = [
          MusicFavorite(
            id: 'fav_vocal',
            title: '海边来信',
            presetId: ctrl.station.id,
            seed: 42,
            bpm: 92,
            caption: 'warm piano',
            durationMs: 30000,
            sizeBytes: 2048,
            createdAtMs: 1000,
            lyricId: draft.id,
            isVocal: true,
          ),
        ];
        await ctrl.loadFavorites();
        await ctrl.playFavorite('fav_vocal');
        await ctrl.setCurrentLyricLockInPlace(true);

        // Rename draft, unlock, then re-lock -> frozen title MUST stay '海边来信'.
        await ctrl.saveLyricDraft(
          id: draft.id,
          title: '重命名后的标题',
          rawLyrics: _fullTrainLyrics,
        );
        await ctrl.setCurrentLyricLockInPlace(false);
        await ctrl.setCurrentLyricLockInPlace(true);
        expect(ctrl.activeTrackFrozenTitle, '海边来信');

        // Delete draft while favorite is playing -> BOTH title and lyrics stay visible!
        await ctrl.deleteLyricDraft(draft.id);
        await tester.pumpWidget(_app(home: _workspaceHost(ctrl)));
        await tester.pumpAndSettle();

        expect(ctrl.activeTrackFrozenTitle, '海边来信');
        expect(ctrl.activeTrackLyrics, contains('末班车开过微凉的长街'));
        expect(find.text('海边来信'), findsOneWidget);
        expect(find.text('末班车开过微凉的长街'), findsOneWidget);
      },
    );

    testWidgets(
      'R2 P2-3: legacy onUnpinLyric fires only on unlock (nextLocked == false) and never on lock',
      (tester) async {
        var unpinCalls = 0;
        final station = FmStation.byId('indie_vocal');
        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: const MusicTuneConfig(
                    presetId: 'indie_vocal',
                    customLyrics: _fullTrainLyrics,
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 0,
                  durationMs: 32000,
                  seekableMs: 32000,
                  isLockedOneShot: false,
                ),
                pinnedLyricTitle: '末班车',
                isLyricLocked: false,
                onUnpinLyric: () => unpinCalls++,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        expect(unpinCalls, 0);

        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: const MusicTuneConfig(
                    presetId: 'indie_vocal',
                    customLyrics: _fullTrainLyrics,
                  ),
                  state: MusicPlaybackState.playing,
                  positionMs: 0,
                  durationMs: 32000,
                  seekableMs: 32000,
                  isLockedOneShot: true,
                ),
                pinnedLyricTitle: '末班车',
                isLyricLocked: true,
                onUnpinLyric: () => unpinCalls++,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        expect(unpinCalls, 1);
      },
    );

    testWidgets(
      'R2 coaxial alignment: lockCenter.dx == gearCenter.dx across 320/390/428 widths',
      (tester) async {
        final station = FmStation.byId('indie_vocal');
        addTearDown(tester.view.reset);

        for (final width in [320.0, 390.0, 428.0]) {
          tester.view.physicalSize = Size(width * 2, 760 * 2);
          tester.view.devicePixelRatio = 2.0;

          await tester.pumpWidget(
            _app(
              home: Scaffold(
                body: Column(
                  children: [
                    VoiceHeader(
                      palette: station.palette,
                      voice: VoiceItem(
                        voiceId: 'v1',
                        rawDisplayName: '轻吟民谣',
                        title: '轻吟民谣',
                        genre: 'Vocal',
                        languageTag: 'zh-CN',
                        previewText: '',
                        palette: station.palette,
                      ),
                      htpActive: true,
                      compact: false,
                      playing: true,
                      amplitude: 0.4,
                      isMusic: true,
                      titleOverride: '轻吟民谣',
                      eyebrowSuffix: 'FM 107.4',
                      onSelect: () {},
                      onFavorite: () {},
                      onShare: () {},
                      onSettings: () {},
                    ),
                    Expanded(
                      child: InfinityFmCanvas(
                        palette: station.palette,
                        viewState: InfinityFmViewState(
                          station: station,
                          tune: const MusicTuneConfig(
                            presetId: 'indie_vocal',
                            customLyrics: _fullTrainLyrics,
                          ),
                          state: MusicPlaybackState.playing,
                          positionMs: 0,
                          durationMs: 32000,
                          seekableMs: 32000,
                          isLockedOneShot: true,
                        ),
                        pinnedLyricTitle: '末班车',
                        onToggleLyricLock: (_) {},
                        onOpenTune: () {},
                        onFavorite: () {},
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          final gearCenter = tester.getCenter(
            find.byWidgetPredicate(
              (w) => w is PlayerIcon && w.symbol == PlayerSymbol.settings,
            ),
          );
          final lockRect = tester.getRect(
            find.byKey(const Key('music_lyric_lock_btn')),
          );
          expect(
            lockRect.center.dx,
            closeTo(gearCenter.dx, 0.01),
            reason: 'width=$width lock center must align coaxially with gear',
          );
          expect(
            lockRect.right,
            closeTo(width - 6.0, 0.01),
            reason: 'width=$width lock right edge must match rightInset 6dp',
          );
        }
      },
    );

    testWidgets(
      '320dp @ 1.35x across zh/en/es/th renders with zero overflow and zero active playback Tickers',
      (tester) async {
        tester.view.physicalSize = const Size(320 * 2, 640 * 2);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final locales = [
          const Locale('zh', 'CN'),
          const Locale('en', 'US'),
          const Locale('es', 'ES'),
          const Locale('th', 'TH'),
        ];

        for (final locale in locales) {
          final isLight = locale.languageCode == 'es';
          final pal = isLight
              ? MorandiPalette.oatKhaki
              : MorandiPalette.slateMist;
          await tester.pumpWidget(
            _app(
              locale: locale,
              textScale: 1.35,
              home: Scaffold(
                body: InfinityFmCanvas(
                  palette: pal,
                  viewState: InfinityFmViewState(
                    station: isLight
                        ? FmStation.byId('morning_folk')
                        : FmStation.byId('indie_vocal'),
                    tune: const MusicTuneConfig(
                      presetId: 'indie_vocal',
                      customLyrics: _fullTrainLyrics,
                    ),
                    state: MusicPlaybackState.playing,
                    segmentId: 'seg_${locale.languageCode}',
                    positionMs: 12000,
                    durationMs: 36000,
                    seekableMs: 36000,
                    isLockedOneShot: true,
                  ),
                  pinnedLyricTitle:
                      'A Very Long Song Title For Narrow Viewport Verification',
                  pinnedTakeIndex: 12,
                  onToggleLyricLock: (_) {},
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull, reason: 'locale=$locale');
          // Strictly zero scheduled frame / continuous playback Ticker.
          expect(
            tester.binding.hasScheduledFrame,
            isFalse,
            reason: 'locale=$locale must not run a persistent playback Ticker',
          );
        }
      },
    );
  });
}
