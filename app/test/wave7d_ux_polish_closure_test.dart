import 'dart:async';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyric_stationery_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

class _ControlledStudioBridge extends FakeVoicePlatformBridge {
  _ControlledStudioBridge({super.engineStatus}) : super(voices: const []);

  Completer<bool>? studioSaveGate;
  bool nextStudioSaveResult = true;
  int studioSaveAttempts = 0;

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    studioSaveAttempts++;
    final gate = studioSaveGate;
    if (gate != null && !gate.isCompleted) {
      final ok = await gate.future;
      if (ok) musicStudioJson = json;
      return ok;
    }
    if (!nextStudioSaveResult) return false;
    musicStudioJson = json;
    return true;
  }
}

EngineStatus _musicReady() => const EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

MusicFavorite _favoriteTrack({
  required String id,
  required String presetId,
  String title = '夜雨成曲',
  String? lyricId,
  int seed = 101,
  String canonicalId = '',
}) => MusicFavorite(
  id: id,
  title: title,
  presetId: presetId,
  seed: seed,
  bpm: 92,
  caption: 'warm piano rain',
  durationMs: 30000,
  sizeBytes: 5760044,
  createdAtMs: 1700000000000,
  lyricId: lyricId,
  canonicalId: canonicalId,
);

MusicCachedTrack _cachedTrack({
  required String id,
  required String presetId,
  String title = '夜雨试唱',
  String? lyricId,
  int seed = 202,
  String canonicalId = '',
  bool isVocal = false,
}) => MusicCachedTrack(
  id: id,
  title: title,
  presetId: presetId,
  seed: seed,
  bpm: 92,
  caption: 'warm piano rain',
  durationMs: 28000,
  sizeBytes: 5120000,
  createdAtMs: 1700000000000,
  lastAccessedAtMs: 1700000001000,
  lyricId: lyricId,
  canonicalId: canonicalId,
  isVocal: isVocal || (lyricId != null && lyricId.isNotEmpty),
);

Finder _closeStationeryBtn() => find.byKey(
  const Key('lyric_stationery_back_btn'),
);

Widget _app({
  required Widget home,
  AppLanguageController? lang,
  Locale locale = const Locale('zh', 'CN'),
  double? textScale,
}) {
  final core = MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    builder: textScale == null
        ? null
        : (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              textScaler: TextScaler.linear(textScale),
            ),
            child: child!,
          ),
    home: home,
  );
  return lang == null
      ? core
      : AppLanguageScope(controller: lang, child: core);
}

Widget _liveWorkspaceHost(
  MusicRadioController ctrl, {
  String? pinnedLyricTitle,
  int? pinnedTakeIndex,
}) {
  return Scaffold(
    body: ListenableBuilder(
      listenable: ctrl,
      builder: (context, _) {
        final ws = InfinityFmWorkspace(
          controller: ctrl,
          pinnedLyricTitle: pinnedLyricTitle,
          pinnedTakeIndex: pinnedTakeIndex,
          onOpenTune: () {},
          onOpenLibrary: () {},
          onOpenBandDirectory: () {},
          onSaveFavorite: () {},
        );
        return ws.buildCanvas(context, ctrl.palette);
      },
    ),
  );
}

void main() {
  group('Wave 7D UX polish closure', () {
    testWidgets(
      '1a. Closing non-empty 写一首歌 opens 2-option confirm sheet (存为草稿 / 删除), Delete discards unsaved text, and Save as Draft keeps inRadioPool == false with zero broadcast toggle',
      (tester) async {
        final bridge = _ControlledStudioBridge(engineStatus: _musicReady());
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
                  body: Column(
                    children: [
                      TextButton(
                        key: const Key('open_write'),
                        onPressed: () =>
                            unawaited(coordinator.openWriteSongSheet()),
                        child: const Text('write'),
                      ),
                      TextButton(
                        key: const Key('open_lib'),
                        onPressed: () => unawaited(
                          coordinator.openLibrarySheet(initialTab: 1),
                        ),
                        child: const Text('lib'),
                      ),
                    ],
                  ),
                );
              },
            ),
          ),
        );

        // 1) Type lyric -> X -> confirm sheet -> Delete discards with 0 saved drafts.
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '丢弃的词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '写一半不想要了',
        );
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('lyric_close_confirm_sheet')),
          findsOneWidget,
        );
        expect(find.text('保存为草稿？'), findsOneWidget);
        expect(find.text('草稿仅保存在词本中，不会在电台里随机演唱'), findsOneWidget);

        // Dismissing confirm sheet keeps editor & typed text intact.
        await tester.tap(
          find.descendant(
            of: find.byKey(const Key('lyric_close_confirm_sheet')),
            matching: find.byIcon(Icons.close_rounded),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(find.text('写一半不想要了'), findsOneWidget);

        // Confirm Delete discards unsaved text with zero user drafts saved.
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsNothing);
        expect(
          ctrl.lyricsNotebook.where((d) => d.title == '丢弃的词'),
          isEmpty,
        );

        // 2) Type lyric -> X -> Save as Draft keeps inRadioPool == false.
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '夜雨草稿',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '雨滴敲在旧窗台',
        );
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();

        final saved = ctrl.lyricsNotebook.firstWhere((d) => d.title == '夜雨草稿');
        expect(saved.inRadioPool, isFalse);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);

        // 3) Library shows 草稿 › as part of the unified row and zero broadcast icons.
        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();
        final draftTagFinder = find.byKey(Key('radio_lyric_draft_${saved.id}'));
        expect(draftTagFinder, findsOneWidget);
        expect(find.text('草稿'), findsOneWidget);
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.broadcast,
          ),
          findsNothing,
        );

        // 4) Tapping directly on the 草稿 › tag re-opens pre-filled editor (does NOT sing); X -> Save as Draft keeps draft.
        await tester.tap(draftTagFinder);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(find.text('雨滴敲在旧窗台'), findsOneWidget);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);

        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(saved.id)?.inRadioPool, isFalse);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);

        // 5) Re-open draft -> Start Singing promotes inRadioPool == true and starts unlocked in radio mode.
        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(Key('radio_lyric_${saved.id}')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(saved.id)?.inRadioPool, isTrue);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.id, saved.id);

        // Confirmed lyric no longer shows 草稿 › in library.
        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();
        expect(find.byKey(Key('radio_lyric_draft_${saved.id}')), findsNothing);
      },
    );

    testWidgets(
      '1b. Existing draft delete via X -> 删除 removes draft, direct 开始唱 promotes immediately (including via RadioTuneSheet), and confirmed/built-in rows sing directly',
      (tester) async {
        final bridge = _ControlledStudioBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final existingDraft = (await ctrl.saveLyricDraft(
          title: '待删草稿',
          rawLyrics: '[verse]\n微风吹散夜色',
        ))!;
        expect(existingDraft.inRadioPool, isFalse);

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
                  body: Column(
                    children: [
                      TextButton(
                        key: const Key('open_lib'),
                        onPressed: () => unawaited(
                          coordinator.openLibrarySheet(initialTab: 1),
                        ),
                        child: const Text('lib'),
                      ),
                      TextButton(
                        key: const Key('open_write'),
                        onPressed: () =>
                            unawaited(coordinator.openWriteSongSheet()),
                        child: const Text('write'),
                      ),
                      TextButton(
                        key: const Key('open_tune'),
                        onPressed: () => unawaited(coordinator.openTuneSheet()),
                        child: const Text('tune'),
                      ),
                    ],
                  ),
                );
              },
            ),
          ),
        );

        // 1) Open existing draft from library -> X -> Delete removes it from notebook.
        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(Key('radio_lyric_${existingDraft.id}')));
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(existingDraft.id), isNull);

        // 2) New lyric -> Start Singing directly promotes inRadioPool == true.
        await tester.tap(find.byKey(const Key('open_write')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '直唱新词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '星光落在钢琴键上',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        final direct = ctrl.lyricsNotebook.firstWhere((d) => d.title == '直唱新词');
        expect(direct.inRadioPool, isTrue);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.id, direct.id);

        // 3) RadioTuneSheet -> 写一首歌 -> Start Singing promotes inRadioPool == true.
        await ctrl.unlockLyricToRadio(startImmediately: false);
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        final writeEntry = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(writeEntry);
        await tester.tap(writeEntry);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '调频台新词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '电波穿过雨后街道',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        final fromTune = ctrl.lyricsNotebook.firstWhere(
          (d) => d.title == '调频台新词',
        );
        expect(fromTune.inRadioPool, isTrue);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.id, fromTune.id);

        // 4) Tapping confirmed lyric in library sings directly (unlocked) without opening editor.
        await ctrl.unlockLyricToRadio(startImmediately: false);
        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(Key('radio_lyric_${direct.id}')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsNothing);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.id, direct.id);

        // 5) Tapping built-in lyric sample sings directly (unlocked) without opening editor.
        final builtIn = LyricDraft.builtInSamples.first;
        await ctrl.unlockLyricToRadio(startImmediately: false);
        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(Key('radio_lyric_${builtIn.id}')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsNothing);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.id, builtIn.id);
      },
    );

    testWidgets(
      '1c. Tune -> 写一首歌 preserves confirmed lyrics on Save as Draft copy, does not promote saved drafts on 生成, promotes unchanged-ID draft on 开始唱, handles delete retry, and protects built-ins',
      (tester) async {
        final bridge = _ControlledStudioBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final confirmed = (await ctrl.saveLyricDraft(
          title: '已确认曲',
          rawLyrics: '[verse]\n原本确认好的词',
        ))!;
        expect(await ctrl.setLyricInRadioPool(confirmed.id, true), isTrue);
        await ctrl.lockLyric(confirmed.id, startImmediately: false);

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

        // (1) Confirmed lyric edited via Tune -> X -> Save as Draft saves a NEW private copy;
        // original stays intact (inRadioPool == true), tapping 生成 does NOT promote the copy.
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '私密草稿副本',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '悄悄改写的新草稿',
        );
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();

        final origAfter = ctrl.studio.lyricById(confirmed.id)!;
        expect(origAfter.inRadioPool, isTrue);
        expect(origAfter.title, '已确认曲');
        expect(origAfter.rawLyrics, contains('原本确认好的词'));

        final copyDraft = ctrl.lyricsNotebook.firstWhere(
          (d) => d.title == '私密草稿副本',
        );
        expect(copyDraft.id, isNot(equals(confirmed.id)));
        expect(copyDraft.inRadioPool, isFalse);

        // Tap 生成 in Tune -> copy stays private & Tune still holds original confirmed lyric.
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(copyDraft.id)?.inRadioPool, isFalse);
        expect(ctrl.tune.activeLyricId, confirmed.id);

        // (2) Brand-new draft saved via Tune (X -> Save as Draft) -> tap 生成 does NOT promote it.
        await ctrl.applyTune(
          ctrl.tune.copyWith(customLyrics: '', clearActiveLyricId: true),
          startImmediately: false,
        );
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '调频台私密新词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '先存下来慢慢看',
        );
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();
        final newPrivate = ctrl.lyricsNotebook.firstWhere(
          (d) => d.title == '调频台私密新词',
        );
        expect(newPrivate.inRadioPool, isFalse);
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(newPrivate.id)?.inRadioPool, isFalse);
        expect(ctrl.tune.activeLyricId, isNull);
        expect(ctrl.tune.customLyrics ?? '', isEmpty);

        // (3) Unchanged-ID unconfirmed draft opened via Tune -> 开始唱 promotes inRadioPool == true.
        await ctrl.lockLyric(newPrivate.id, startImmediately: false);
        expect(ctrl.tune.activeLyricId, newPrivate.id);
        expect(ctrl.studio.lyricById(newPrivate.id)?.inRadioPool, isFalse);
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(newPrivate.id)?.inRadioPool, isTrue);

        // (4) Existing user lyric opened via Tune -> X -> 删除: failure keeps sheet open with error,
        // retry on success deletes it from notebook and clears Tune selection.
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();

        bridge.nextStudioSaveResult = false;
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(find.byKey(const Key('lyric_save_error')), findsOneWidget);
        expect(ctrl.studio.lyricById(newPrivate.id), isNotNull);

        bridge.nextStudioSaveResult = true;
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(newPrivate.id), isNull);
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_open_stationery_btn')),
            matching: find.textContaining('调频台私密新词'),
          ),
          findsNothing,
        );
        Navigator.of(rootCtx).pop();
        await tester.pumpAndSettle();

        // (5) Built-in lyric opened via Tune -> X -> 删除 must NOT delete the built-in lyric;
        // editing built-in lyric -> X -> 存为草稿 saves a separate private draft copy (id == null)
        // leaving original built-in untouched.
        final builtIn = LyricDraft.builtInSamples.first;
        final builtInOrigRaw = builtIn.rawLyrics;
        await ctrl.lockLyric(builtIn.id, startImmediately: false);
        await tester.tap(find.byKey(const Key('open_tune')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_discard_btn')));
        await tester.pumpAndSettle();
        expect(ctrl.studio.lyricById(builtIn.id), isNotNull);

        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '内置改编私密草稿',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '改写内置示例后的私密段落',
        );
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();

        final builtInAfter = ctrl.studio.lyricById(builtIn.id)!;
        expect(builtInAfter.isBuiltIn, isTrue);
        expect(builtInAfter.rawLyrics, builtInOrigRaw);
        final builtInCopy = ctrl.lyricsNotebook.firstWhere(
          (d) => d.title == '内置改编私密草稿',
        );
        expect(builtInCopy.id, isNot(equals(builtIn.id)));
        expect(builtInCopy.isBuiltIn, isFalse);
        expect(builtInCopy.inRadioPool, isFalse);

        Navigator.of(rootCtx).pop();
        await tester.pumpAndSettle();
      },
    );

    testWidgets(
      '1c. RadioTuneSheet keeps editor frozen while onSaveLyricDraft awaits, passes null id for built-in copy, and defers promotion to atomic singLyricImmediately',
      (tester) async {
        final builtIn = LyricDraft.builtInSamples.first;
        final recordedSaveIds = <String?>[];
        final saveGate = Completer<LyricDraft?>();
        final tuneResults = <MusicTuneConfig?>[];
        var saveCallCount = 0;

        await tester.pumpWidget(
          _app(
            home: Builder(
              builder: (ctx) => Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    ElevatedButton(
                      key: const Key('open_tune_builtin'),
                      onPressed: () async {
                        tuneResults.add(
                          await showRadioTuneSheet(
                            context: ctx,
                            palette: FmStation.defaultStations.first.palette,
                            currentTune: MusicTuneConfig(
                              presetId: 'lofi_piano',
                              customLyrics: builtIn.rawLyrics,
                              activeLyricId: builtIn.id,
                            ),
                            hooks: RadioComposerHooks(
                              lyricsNotebook: [builtIn],
                              onSaveLyricDraft: ({
                                String? id,
                                required String title,
                                required String rawLyrics,
                              }) {
                                recordedSaveIds.add(id);
                                saveCallCount++;
                                if (saveCallCount == 2) {
                                  return saveGate.future;
                                }
                                return Future.value(
                                  LyricDraft(
                                    id: id ?? 'copy_from_builtin',
                                    title: title,
                                    rawLyrics: rawLyrics,
                                    updatedAtMs: 1700000009000,
                                    inRadioPool: false,
                                  ),
                                );
                              },
                            ),
                          ),
                        );
                      },
                      child: const Text('Open Tune Builtin'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_builtin')));
        await tester.pumpAndSettle();

        // First: edit built-in and Save as Draft -> verifies id passed to onSaveLyricDraft is null.
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_close_save_draft_btn')));
        await tester.pumpAndSettle();
        expect(recordedSaveIds, [null]);
        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);

        // Second: open editor again and tap Start Singing with delayed save completion.
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();

        // While save is pending, the editor MUST remain open & frozen (blocking Tune interaction).
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(tuneResults, isEmpty);
        expect(recordedSaveIds, [null, null]);

        // Resolve save with private draft (inRadioPool: false) -> editor pops cleanly and
        // Tune returns strictly ONE MusicTuneConfig so coordinator can promote atomically.
        saveGate.complete(
          LyricDraft(
            id: 'copy_from_builtin',
            title: builtIn.title,
            rawLyrics: builtIn.rawLyrics,
            updatedAtMs: 1700000009001,
            inRadioPool: false,
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('lyric_stationery_sheet')), findsNothing);
        expect(find.byKey(const Key('radio_tune_sheet')), findsNothing);
        expect(tuneResults.length, 1);
        expect(tuneResults.single, isNotNull);
        expect(tuneResults.single!.activeLyricId, 'copy_from_builtin');
      },
    );

    testWidgets(
      '2. Main stage pinned row omits #1 for single take, renders inline #2 with single Semantics label, updates on selectTake, and hides #N on revision mismatch or invalid override',
      (tester) async {
        final semanticsHandle = tester.ensureSemantics();
        try {
          final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '夜雨',
          rawLyrics: '[verse]\n窗外雨声轻落',
        ))!;

        // Lock lyric and start Take #1.
        await ctrl.lockLyric(draft.id, startImmediately: true);
        final seg1 = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            presetId: ctrl.station.id,
            positionMs: 4000,
            durationMs: 24000,
            seekableMs: 24000,
          ),
        );
        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cachedTrack(
              id: seg1,
              presetId: ctrl.station.id,
              title: '夜雨 #1',
              lyricId: draft.id,
              seed: ctrl.currentSeed,
            ),
          ],
        );
        await ctrl.loadSessionHistory();

        await tester.pumpWidget(_app(home: _liveWorkspaceHost(ctrl)));
        await tester.pumpAndSettle();

        final lockFinder = find.byKey(const Key('music_lyric_lock_btn'));
        expect(lockFinder, findsOneWidget);
        expect(find.text('夜雨'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(find.textContaining('#1'), findsNothing);
        expect(find.textContaining('Take #'), findsNothing);
        expect(tester.getSemantics(lockFinder).label, '解锁回自由电台');

        // Reroll to create Take #2 for the same lyric revision.
        await ctrl.rerollLockedLyric();
        final seg2 = ctrl.segmentId;
        expect(seg2, isNot(equals(seg1)));
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg2,
            presetId: ctrl.station.id,
            positionMs: 3000,
            durationMs: 24000,
            seekableMs: 24000,
          ),
        );
        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            ...bridge.musicSessionHistory.tracks,
            _cachedTrack(
              id: seg2,
              presetId: ctrl.station.id,
              title: '夜雨 #2',
              lyricId: draft.id,
              seed: ctrl.currentSeed,
            ),
          ],
        );
        await ctrl.loadSessionHistory();
        await tester.pumpAndSettle();

        final takes = ctrl.takesForLyric(draft.id, revision: draft.revision);
        expect(takes.length, 2);
        expect(find.text('夜雨'), findsOneWidget);
        expect(find.text('#2'), findsOneWidget);
        expect(find.textContaining('Take #'), findsNothing);
        expect(tester.getSemantics(lockFinder).label, '解锁回自由电台');

        // Switch back to Take #1 via selectTake.
        final take1 = takes.firstWhere((t) => t.takeIndex == 1);
        final switched = await ctrl.selectTake(take1.takeId);
        expect(switched, isTrue);
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: take1.segmentId,
            presetId: ctrl.station.id,
            positionMs: 1000,
            durationMs: 24000,
            seekableMs: 24000,
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('夜雨'), findsOneWidget);
        expect(find.text('#1'), findsOneWidget);
        expect(tester.getSemantics(lockFinder).label, '解锁回自由电台');

        // Invalid explicit override (<= 0) is ignored and falls back to resolved take index.
        await tester.pumpWidget(
          _app(home: _liveWorkspaceHost(ctrl, pinnedTakeIndex: 0)),
        );
        await tester.pumpAndSettle();
        expect(find.text('夜雨'), findsOneWidget);
        expect(find.text('#1'), findsOneWidget);

        // Editing lyric text bumps revision to 2 -> activeTake (rev 1) mismatches -> hides #N!
        final edited = await ctrl.saveLyricDraft(
          id: draft.id,
          title: '夜雨',
          rawLyrics: '[verse]\n窗外雨声轻落\n[chorus]\n新写的一句副歌',
        );
        expect(edited?.revision, 2);
        await tester.pumpWidget(_app(home: _liveWorkspaceHost(ctrl)));
        await tester.pumpAndSettle();
        expect(find.text('夜雨'), findsOneWidget);
        expect(find.textContaining('#1'), findsNothing);
        expect(find.textContaining('#2'), findsNothing);
        expect(tester.getSemantics(lockFinder).label, '解锁回自由电台');
        } finally {
          semanticsHandle.dispose();
        }
      },
    );

    testWidgets(
      '3. Library vocal re-sing Pin & shared favorite-first canonical dedupe (same canonicalId, legacy empty canonicalId, and distinct un-favorited take)',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: '雨夜信札',
          rawLyrics: '[verse]\n雨滴敲着旧窗棂\n[chorus]\n写一封信给风听',
        ))!;

        // (a) Favorite with explicit canonicalId + distinct cached ID sharing same canonicalId.
        final favCanon = _favoriteTrack(
          id: 'fav_100',
          presetId: 'lofi_piano',
          title: '雨夜收藏版_canon',
          lyricId: draft.id,
          seed: 100,
          canonicalId: 'canon_shared_100',
        );
        final cachedCanonDup = _cachedTrack(
          id: 'cached_100',
          presetId: 'lofi_piano',
          title: '雨夜缓存重复_canon',
          lyricId: draft.id,
          seed: 999,
          canonicalId: 'canon_shared_100',
        );

        // (b) Favorite with empty canonicalId + distinct cached ID sharing legacy (presetId, seed, lyricId).
        final favLegacy = _favoriteTrack(
          id: 'fav_legacy',
          presetId: 'lofi_piano',
          title: '雨夜收藏版_legacy',
          lyricId: draft.id,
          seed: 303,
        );
        final cachedLegacyDup = _cachedTrack(
          id: 'cached_legacy',
          presetId: 'lofi_piano',
          title: '雨夜缓存重复_legacy',
          lyricId: draft.id,
          seed: 303,
        );

        // (c) Genuinely separate un-favorited take + duplicate recent entry with same canonicalId.
        final cachedUnique = _cachedTrack(
          id: 'cached_200',
          presetId: 'lofi_piano',
          title: '雨夜试唱热缓存',
          lyricId: draft.id,
          seed: 200,
          canonicalId: 'canon_unique_200',
        );
        final cachedUniqueDup = _cachedTrack(
          id: 'cached_200_copy',
          presetId: 'lofi_piano',
          title: '雨夜试唱重复副本',
          lyricId: draft.id,
          seed: 201,
          canonicalId: 'canon_unique_200',
        );

        final favInst = _favoriteTrack(
          id: 'fav_inst_1',
          presetId: 'rainy_jazz',
          title: '纯爵士夜色',
        );
        final cachedInst = _cachedTrack(
          id: 'rec_inst_1',
          presetId: 'rainy_jazz',
          title: '纯器乐热缓存',
        );

        bridge.musicFavorites = [favCanon, favLegacy, favInst];
        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            cachedCanonDup,
            cachedLegacyDup,
            cachedUnique,
            cachedUniqueDup,
            cachedInst,
          ],
        );
        await ctrl.loadFavorites();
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
                    key: const Key('open_lib'),
                    onPressed: () =>
                        unawaited(coordinator.openLibrarySheet(initialTab: 0)),
                    child: const Text('lib'),
                  ),
                );
              },
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_lib')));
        await tester.pumpAndSettle();

        // Wave 9A: openLibrarySheet(initialTab: 0) lands on Station Playlist; drill into Favorites.
        await tester.tap(find.byKey(const Key('radio_open_favorites_subview_btn')));
        await tester.pumpAndSettle();

        // Pin shown on vocal favorite, absent on instrumental favorite.
        expect(find.byKey(Key('radio_fav_pin_${favCanon.id}')), findsOneWidget);
        expect(find.byKey(Key('radio_fav_pin_${favInst.id}')), findsNothing);

        // Expand recent cache and check Pin visibility.
        await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(Key('radio_recent_pin_${cachedUnique.id}')),
          findsOneWidget,
        );
        expect(
          find.byKey(Key('radio_recent_pin_${cachedInst.id}')),
          findsNothing,
        );

        // Back to Station Playlist, then open Lyrics sub-view: exact count = 2 favorites + 1 unique un-favorited take = 3 (NOT 6!).
        await tester.tap(find.byKey(const Key('radio_library_back_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_open_lyrics_subview_btn')));
        await tester.pumpAndSettle();
        final countBtn = find.byKey(Key('radio_lyric_count_${draft.id}'));
        expect(countBtn, findsOneWidget);
        expect(
          find.descendant(of: countBtn, matching: find.textContaining('3')),
          findsOneWidget,
        );

        // Filter songs by lyric: shows BOTH favorites + ONLY the single unique un-favorited take.
        await tester.tap(countBtn);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_songs_filter_label')), findsOneWidget);
        expect(find.text('雨夜收藏版_canon'), findsOneWidget);
        expect(find.text('雨夜收藏版_legacy'), findsOneWidget);
        expect(find.text('雨夜试唱热缓存'), findsOneWidget);
        expect(find.text('雨夜缓存重复_canon'), findsNothing);
        expect(find.text('雨夜缓存重复_legacy'), findsNothing);
        expect(find.text('雨夜试唱重复副本'), findsNothing);
        expect(find.text('纯爵士夜色'), findsNothing);

        // Tap recent vocal Pin -> locks lyric and closes sheet.
        await tester.tap(
          find.byKey(Key('radio_recent_pin_${cachedUnique.id}')),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_library_sheet')), findsNothing);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.id, draft.id);
      },
    );

    testWidgets(
      '4. Cold tuning never renders Skip link; backend returnToPreviousStation() still returns to previous cached station with 0 NPU musicStart',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        bridge.musicFavorites = [
          _favoriteTrack(
            id: 'fav_prev_ready',
            presetId: 'lofi_piano',
            title: '已缓存旧电台',
          ),
        ];
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();
        expect(ctrl.station.id, 'lofi_piano');
        expect(ctrl.stationReadiness('lofi_piano'), StationReadiness.ready);

        await ctrl.selectStation('city_pop', startImmediately: true);
        expect(ctrl.previousStationId, 'lofi_piano');
        expect(ctrl.state, MusicPlaybackState.generating);
        expect(ctrl.positionMs, 0);

        await tester.pumpWidget(
          _app(home: _liveWorkspaceHost(ctrl)),
        );
        await tester.pump();
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );

        // Backend returnToPreviousStation() stays intact and zero-NPU.
        final startsBeforeReturn = bridge.musicStartCalls.length;
        await ctrl.returnToPreviousStation();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        expect(ctrl.station.id, 'lofi_piano');
        expect(bridge.musicStartCalls.length, startsBeforeReturn);
        expect(bridge.musicPlayedFavoriteIds, contains('fav_prev_ready'));

        // Deleted custom previousStationId still hides Skip link.
        final customBridge = FakeVoicePlatformBridge(
          engineStatus: _musicReady(),
        );
        final customCtrl = MusicRadioController(
          bridge: customBridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(customCtrl.dispose);
        await customCtrl.activate();
        final customStation = (await customCtrl.createCustomStation(
          frequencyMhz: 93.4,
          name: '临时电台',
          caption: 'ambient tape',
          bpm: 88,
          paletteIndex: 2,
          select: true,
        ))!;
        await customCtrl.selectStation('city_pop', startImmediately: true);
        expect(customCtrl.previousStationId, customStation.id);
        expect(await customCtrl.deleteCustomStation(customStation.id), isTrue);
        expect(
          customCtrl.stations.any((s) => s.id == customStation.id),
          isFalse,
        );
        await tester.pumpWidget(
          _app(home: _liveWorkspaceHost(customCtrl)),
        );
        await tester.pump();
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);

        // Without previousStationId, Skip stays hidden.
        final freshBridge = FakeVoicePlatformBridge(
          engineStatus: _musicReady(),
        );
        final freshCtrl = MusicRadioController(
          bridge: freshBridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(freshCtrl.dispose);
        await freshCtrl.activate();
        await freshCtrl.togglePlayPause();
        expect(freshCtrl.previousStationId, isNull);
        expect(freshCtrl.state, MusicPlaybackState.generating);

        await tester.pumpWidget(
          _app(home: _liveWorkspaceHost(freshCtrl)),
        );
        await tester.pump();
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
      },
    );

    testWidgets(
      '5. Real 320dp viewport @ 1.35x modal route textScaler has zero RenderFlex overflow across Songs, Lyrics (draft + confirmed), filtered Songs, and lyric_close_confirm_sheet',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1440);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final errors = <FlutterErrorDetails>[];
        final prevOnError = FlutterError.onError;
        FlutterError.onError = errors.add;
        addTearDown(() => FlutterError.onError = prevOnError);

        final confirmed = const LyricDraft(
          id: 'lyric_narrow_1',
          title: '很长很长的深夜雨声词稿标题用于测试溢出边界',
          rawLyrics: '[verse]\n雨落在城市霓虹与玻璃窗之间闪烁着温柔光线',
          isBuiltIn: false,
          inRadioPool: true,
        );
        final unconfirmedDraft = const LyricDraft(
          id: 'lyric_narrow_draft',
          title: '很长很长的未确认草稿标题测试窄屏极限布局',
          rawLyrics: '[verse]\n未确认的草稿只在词本里轻声躺着',
          isBuiltIn: false,
          inRadioPool: false,
        );
        final fav = _favoriteTrack(
          id: 'fav_narrow_1',
          presetId: 'lofi_piano',
          title: '超长收藏歌曲标题测试窄屏极限布局与三个操作按钮并排',
          lyricId: confirmed.id,
          seed: 11,
        );
        final recent = _cachedTrack(
          id: 'rec_narrow_1',
          presetId: 'rainy_jazz',
          title: '超长热缓存曲目标题测试窄屏布局',
          lyricId: confirmed.id,
          seed: 22,
        );

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;

        await tester.pumpWidget(
          _app(
            lang: lang,
            textScale: 1.35,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: Column(
                    children: [
                      TextButton(
                        key: const Key('open_narrow'),
                        onPressed: () => unawaited(
                          showRadioStationLibrarySheet(
                            context: rootCtx,
                            palette: MorandiPalette.slateMist,
                            favorites: [fav],
                            recentTracks: [recent],
                            lyrics: [confirmed, unconfirmedDraft],
                            playingFavoriteId: fav.id,
                            playbackState: MusicPlaybackState.playing,
                            onPlayFavorite: (_) {},
                            onDeleteFavorite: (_) async => true,
                            onShareFavorite: (_) {},
                            onImportPoster: () {},
                            onPlayCachedTrack: (_) {},
                            onPromoteCachedToFavorite: (_) async => true,
                            onSelectLyric: (_) {},
                            onEditDraft: (_) {},
                            onSwitchToInstrumental: () {},
                            onCreateLyric: () {},
                            onDeleteLyric: (_) async => true,
                            languageController: lang,
                          ),
                        ),
                        child: const Text('open'),
                      ),
                      TextButton(
                        key: const Key('open_confirm_narrow'),
                        onPressed: () => unawaited(
                          showLyricStationerySheet(
                            context: rootCtx,
                            palette: MorandiPalette.slateMist,
                            initialTitle: unconfirmedDraft.title,
                            initialRawLyrics: unconfirmedDraft.rawLyrics,
                            languageController: lang,
                          ),
                        ),
                        child: const Text('confirm'),
                      ),
                    ],
                  ),
                );
              },
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_narrow')));
        await tester.pumpAndSettle();

        final sheetFinder = find.byKey(const Key('radio_library_sheet'));
        expect(tester.getSize(sheetFinder).width, lessThanOrEqualTo(320.0));
        expect(
          MediaQuery.textScalerOf(tester.element(sheetFinder)).scale(10),
          13.5,
        );

        // (1) Songs tab with vocal favorite + expanded recent vocal track.
        await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
        await tester.pumpAndSettle();
        expect(find.byKey(Key('radio_fav_pin_${fav.id}')), findsOneWidget);
        expect(
          find.byKey(Key('radio_recent_pin_${recent.id}')),
          findsOneWidget,
        );

        // (2) Lyrics tab with confirmed row (count + delete) and draft row (草稿 › + delete), zero broadcast buttons.
        await tester.tap(find.byKey(const Key('radio_tab_lyrics')));
        await tester.pumpAndSettle();
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.broadcast,
          ),
          findsNothing,
        );
        expect(
          find.byKey(Key('radio_lyric_count_${confirmed.id}')),
          findsOneWidget,
        );
        expect(
          find.byKey(Key('radio_lyric_draft_${unconfirmedDraft.id}')),
          findsOneWidget,
        );
        expect(
          find.byKey(Key('radio_lyric_delete_${confirmed.id}')),
          findsOneWidget,
        );

        // (3) Lyric-filtered Songs tab showing both favorite and un-favorited recent row.
        await tester.tap(find.byKey(Key('radio_lyric_count_${confirmed.id}')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_songs_filter_label')), findsOneWidget);
        expect(find.byKey(Key('radio_fav_pin_${fav.id}')), findsOneWidget);
        expect(
          find.byKey(Key('radio_recent_pin_${recent.id}')),
          findsOneWidget,
        );

        // (4) Close library and verify lyric_close_confirm_sheet at real 320dp @ 1.35x.
        Navigator.of(rootCtx).pop();
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('open_confirm_narrow')));
        await tester.pumpAndSettle();
        await tester.tap(_closeStationeryBtn());
        await tester.pumpAndSettle();
        final confirmFinder = find.byKey(
          const Key('lyric_close_confirm_sheet'),
        );
        expect(confirmFinder, findsOneWidget);
        expect(tester.getSize(confirmFinder).width, lessThanOrEqualTo(320.0));
        expect(
          MediaQuery.textScalerOf(tester.element(confirmFinder)).scale(10),
          13.5,
        );
        expect(
          find.byKey(const Key('lyric_close_save_draft_btn')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('lyric_close_discard_btn')),
          findsOneWidget,
        );

        expect(errors, isEmpty);
      },
    );
  });
}
