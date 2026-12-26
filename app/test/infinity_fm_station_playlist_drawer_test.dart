import 'dart:async';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/l10n/app_localizations.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:flutter/rendering.dart';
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

Color _blend(Color fg, Color bg) => Color.alphaBlend(fg, bg);

EngineStatus _musicReady() => const EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

Widget _host({
  required Widget child,
  Locale locale = const Locale('zh'),
  Size? size,
  double textScale = 1.0,
  AppLanguageController? languageController,
  List<NavigatorObserver> navigatorObservers = const [],
}) {
  final app = MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppLocalizations.localizationsDelegates,
    navigatorObservers: navigatorObservers,
    builder: (context, appChild) {
      final base = MediaQuery.of(context);
      return MediaQuery(
        data: base.copyWith(
          size: size ?? base.size,
          textScaler: TextScaler.linear(textScale),
          disableAnimations: true,
        ),
        child: appChild!,
      );
    },
    home: Scaffold(body: child),
  );
  return languageController == null
      ? app
      : AppLanguageScope(controller: languageController, child: app);
}

StationPlaylistEntry _sampleLive({
  String key = 'live_1',
  String title = '《深夜雨滴》',
  int? bpm = 84,
  bool isPlaying = true,
  bool isGenerating = false,
  bool isFavorited = false,
  TakeFavoriteStatus favoriteStatus = TakeFavoriteStatus.notFavorited,
  bool isVocal = true,
  String? favoriteId,
  String canonicalId = '',
}) => StationPlaylistEntry(
  key: key,
  canonicalId: canonicalId.isNotEmpty ? canonicalId : 'canon_$key',
  source: StationPlaylistEntrySource.live,
  stationId: 'lofi_piano',
  title: title,
  durationMs: 185000,
  bpm: bpm,
  isVocal: isVocal,
  isCurrent: true,
  isPlaying: isPlaying,
  isGenerating: isGenerating,
  isFavorited: isFavorited,
  favoriteStatus: favoriteStatus,
  favoriteId: favoriteId,
  liveSegmentId: 'seg_1',
);

StationPlaylistEntry _sampleHistory({
  required String key,
  String title = '旧时光钢琴曲',
  bool isFavorited = false,
  bool isVocal = false,
  int durationMs = 142000,
  int bpm = 84,
  StationPlaylistEntrySource source = StationPlaylistEntrySource.cached,
  String? favoriteId,
  String canonicalId = '',
}) => StationPlaylistEntry(
  key: key,
  canonicalId: canonicalId.isNotEmpty ? canonicalId : 'canon_$key',
  source: source,
  stationId: 'lofi_piano',
  title: title,
  durationMs: durationMs,
  bpm: bpm,
  isVocal: isVocal,
  isFavorited: isFavorited,
  favoriteStatus: isFavorited
      ? TakeFavoriteStatus.saved
      : TakeFavoriteStatus.notFavorited,
  cachedTrackId: source == StationPlaylistEntrySource.cached ? key : null,
  favoriteId:
      favoriteId ?? (source == StationPlaylistEntrySource.favorite ? key : null),
);

MusicFavorite _fav(
  String id, {
  String title = '晨光吉他曲',
  String presetId = 'morning_folk',
  String? lyricId,
  String? canonicalId,
}) => MusicFavorite(
  id: id,
  title: title,
  caption: 'warm acoustic guitar',
  durationMs: 128000,
  sizeBytes: 2048000,
  createdAtMs: 1000,
  presetId: presetId,
  seed: 42,
  bpm: 102,
  lyricId: lyricId,
  canonicalId: canonicalId ?? 'canon_$id',
);

MusicCachedTrack _cached(
  String id, {
  String presetId = 'lofi_piano',
  String title = '旧时光钢琴',
  int seed = 10,
  int createdAtMs = 1000,
  int lastAccessedAtMs = 2000,
  int lastPlayedAtMs = 2000,
  bool isVocal = false,
  String? lyricId,
  String canonicalId = '',
}) => MusicCachedTrack(
  id: id,
  title: title,
  presetId: presetId,
  seed: seed,
  bpm: 84,
  caption: 'warm felt piano',
  durationMs: 90000,
  sizeBytes: 1024000,
  createdAtMs: createdAtMs,
  lastAccessedAtMs: lastAccessedAtMs,
  isVocal: isVocal,
  lyricId: lyricId,
  canonicalId: canonicalId,
  stats: MusicTrackStats(lastPlayedAtMs: lastPlayedAtMs),
);

LyricDraft _lyric(
  String id, {
  String title = '夏夜微风',
  bool inRadioPool = true,
}) => LyricDraft(
  id: id,
  title: title,
  rawLyrics: '[verse]\n微风吹过安静的阳台\n灯光在窗边慢慢晃开',
  isBuiltIn: false,
  inRadioPool: inRadioPool,
);

class _PlaylistBridge extends FakeVoicePlatformBridge {
  _PlaylistBridge({super.engineStatus}) : super(voices: const []);

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicPromoteCachedToFavorite(String id) async {
    musicPromotedCachedIds.add(id);
    final match = musicSessionHistory.tracks
        .where((t) => t.id == id)
        .firstOrNull;
    if (match == null) {
      return (ok: false, code: 'NOT_FOUND', favorite: null);
    }
    final fav = MusicFavorite(
      id: 'fav_promoted_$id',
      title: match.title,
      presetId: match.presetId,
      seed: match.seed,
      bpm: match.bpm,
      caption: match.caption,
      durationMs: match.durationMs,
      sizeBytes: match.sizeBytes,
      createdAtMs: match.createdAtMs,
      lyricId: match.lyricId,
      isVocal: match.isVocal,
      canonicalId: match.canonicalId,
    );
    musicFavorites = [fav, ...musicFavorites];
    return (ok: true, code: 'OK', favorite: fav);
  }
}

class _LivePlaylistState extends ChangeNotifier {
  _LivePlaylistState(this.entries);
  List<StationPlaylistEntry> entries;

  void update(List<StationPlaylistEntry> next) {
    entries = next;
    notifyListeners();
  }
}

void main() {
  group('cleanPlaylistDisplayTitle helper', () {
    test(
      'strips guillemets (including partial suffixes) and filesystem leaks safely',
      () {
        expect(cleanPlaylistDisplayTitle('《夏夜微风》'), equals('夏夜微风'));
        expect(cleanPlaylistDisplayTitle('《末班车》 #2'), equals('末班车 #2'));
        expect(cleanPlaylistDisplayTitle('《《嵌套歌名》》'), equals('嵌套歌名'));
        expect(cleanPlaylistDisplayTitle('《孤立书名号'), equals('孤立书名号'));
        expect(cleanPlaylistDisplayTitle('/data/user/0/secret.wav'), equals(''));
        expect(cleanPlaylistDisplayTitle('普通歌名 #2'), equals('普通歌名 #2'));
      },
    );
  });

  group('Station Playlist Drawer — Alignment & 0 fps Guards', () {
    testWidgets(
      'three vertical axes (left icons, titles, right hearts) align at exact 0.0px',
      (tester) async {
        final entries = [
          _sampleLive(key: 'now', title: '深夜雨滴'),
          _sampleHistory(
            key: 'hist_1',
            title: '非常长的一段历史曲名用于验证同轴左对齐不偏移',
            isVocal: true,
            isFavorited: true,
          ),
          _sampleHistory(key: 'hist_2', title: '雾海琴声', isVocal: false),
        ];

        await tester.pumpWidget(
          _host(
            size: const Size(390, 844),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_playlist'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  stationPlaylist: entries,
                  favorites: [_fav('f1')],
                  lyrics: [_lyric('l1')],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onPlayOrTogglePlaylistEntry: (_) async => true,
                  onTogglePlaylistEntryFavorite: (_) async => true,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_playlist')));
        await tester.pumpAndSettle();

        final topFavIcon = tester.getCenter(
          find.byKey(const Key('radio_quick_favorites_icon')),
        );
        final row0Icon = tester.getCenter(
          find.byKey(const Key('radio_playlist_leading_now')),
        );
        final row1Dot = tester.getCenter(
          find.byKey(const Key('radio_playlist_leading_hist_1')),
        );
        final row2Dot = tester.getCenter(
          find.byKey(const Key('radio_playlist_leading_hist_2')),
        );

        // Axis 1: top Favorites heart + Row 0 playing glyph + Rows 1..2 dots (exact 0.0px)
        expect(topFavIcon.dx, equals(row0Icon.dx));
        expect(row0Icon.dx, equals(row1Dot.dx));
        expect(row1Dot.dx, equals(row2Dot.dx));

        // Axis 2: song title left edges (exact 0.0px)
        final row0Title = tester.getRect(
          find.byKey(const Key('radio_playlist_title_now')),
        );
        final row1Title = tester.getRect(
          find.byKey(const Key('radio_playlist_title_hist_1')),
        );
        final row2Title = tester.getRect(
          find.byKey(const Key('radio_playlist_title_hist_2')),
        );
        expect(row0Title.left, equals(row1Title.left));
        expect(row1Title.left, equals(row2Title.left));

        // Axis 3: rendered PlayerIcon centers for both outline and filled hearts (exact 0.0px)
        final row0Heart = tester.getCenter(
          find.descendant(
            of: find.byKey(const Key('radio_playlist_heart_now')),
            matching: find.byType(PlayerIcon),
          ),
        );
        final row1Heart = tester.getCenter(
          find.descendant(
            of: find.byKey(const Key('radio_playlist_heart_hist_1')),
            matching: find.byType(PlayerIcon),
          ),
        );
        final row2Heart = tester.getCenter(
          find.descendant(
            of: find.byKey(const Key('radio_playlist_heart_hist_2')),
            matching: find.byType(PlayerIcon),
          ),
        );
        expect(row0Heart.dx, equals(row1Heart.dx));
        expect(row1Heart.dx, equals(row2Heart.dx));

        // Outer 《》 stripped on Row 0 title
        expect(find.text('深夜雨滴'), findsOneWidget);
        expect(find.text('《深夜雨滴》'), findsNothing);
      },
    );

    testWidgets(
      'strict 0 fps: active playing / generating rows have zero Ticker or animated widgets',
      (tester) async {
        final state = _LivePlaylistState([
          _sampleLive(key: 'now', isPlaying: true, isGenerating: false),
          _sampleHistory(key: 'hist_1'),
        ]);
        addTearDown(state.dispose);

        await tester.pumpWidget(
          _host(
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_playlist'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  listenable: state,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  liveStationPlaylist: () => state.entries,
                  lyrics: const [],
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
        );

        await tester.tap(find.byKey(const Key('open_playlist')));
        await tester.pumpAndSettle();

        final playlistView = find.byKey(
          const Key('radio_station_playlist_view'),
        );
        expect(playlistView, findsOneWidget);
        expect(
          tester
              .widget<Icon>(find.byKey(const Key('radio_playlist_leading_now')))
              .icon,
          equals(Icons.graphic_eq_rounded),
        );
        expect(tester.binding.hasScheduledFrame, isFalse);
        expect(
          find.descendant(
            of: playlistView,
            matching: find.byType(CircularProgressIndicator),
          ),
          findsNothing,
        );
        expect(
          find.descendant(
            of: playlistView,
            matching: find.byType(AnimatedIcon),
          ),
          findsNothing,
        );
        // Zero AnimatedWidget / ImplicitlyAnimatedWidget / Material / InkWell inside playlist view
        final viewElement = tester.element(playlistView);
        var hasAnimated = false;
        void visit(Element e) {
          if (e.widget is AnimatedWidget ||
              e.widget is ImplicitlyAnimatedWidget ||
              e.widget is Material ||
              e.widget is InkWell) {
            hasAnimated = true;
          }
          e.visitChildElements(visit);
        }

        viewElement.visitChildElements(visit);
        expect(hasAnimated, isFalse);

        // Switch to paused and generating states — still strictly 0 fps
        state.update([
          _sampleLive(key: 'now', isPlaying: false),
          _sampleHistory(key: 'hist_1'),
        ]);
        await tester.pump();
        expect(
          tester
              .widget<Icon>(find.byKey(const Key('radio_playlist_leading_now')))
              .icon,
          equals(Icons.pause_rounded),
        );
        expect(tester.binding.hasScheduledFrame, isFalse);

        state.update([
          _sampleLive(key: 'now', isPlaying: false, isGenerating: true),
          _sampleHistory(key: 'hist_1'),
        ]);
        await tester.pump();
        expect(
          tester
              .widget<Icon>(find.byKey(const Key('radio_playlist_leading_now')))
              .icon,
          equals(Icons.more_horiz_rounded),
        );
        expect(tester.binding.hasScheduledFrame, isFalse);
      },
    );
  });

  group('Station Playlist Drawer — Interactions & Navigation', () {
    testWidgets(
      'in-place heart toggle stays open, blocks double-tap in flight, and updates live',
      (tester) async {
        final state = _LivePlaylistState([
          _sampleLive(key: 'now', isFavorited: false),
          _sampleHistory(key: 'hist_1', isFavorited: false),
        ]);
        addTearDown(state.dispose);

        final favGate = Completer<bool>();
        final favCalls = <String>[];
        final playCalls = <String>[];

        await tester.pumpWidget(
          _host(
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_playlist'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  listenable: state,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  liveStationPlaylist: () => state.entries,
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onPlayOrTogglePlaylistEntry: (e) async {
                    playCalls.add(e.key);
                    return true;
                  },
                  onTogglePlaylistEntryFavorite: (e) async {
                    favCalls.add(e.key);
                    return favGate.future;
                  },
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_playlist')));
        await tester.pumpAndSettle();

        // Double tap heart while in flight — second tap ignored
        await tester.tap(find.byKey(const Key('radio_playlist_heart_now')));
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_playlist_heart_now')));
        await tester.pump();
        expect(favCalls, equals(['now']));
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );
        expect(playCalls, isEmpty);

        // Complete request and reflect live state
        state.update([
          _sampleLive(key: 'now', isFavorited: true),
          _sampleHistory(key: 'hist_1', isFavorited: false),
        ]);
        favGate.complete(true);
        await tester.pumpAndSettle();

        final heartIcon = tester.widget<PlayerIcon>(
          find.descendant(
            of: find.byKey(const Key('radio_playlist_heart_now')),
            matching: find.byType(PlayerIcon),
          ),
        );
        expect(heartIcon.symbol, equals(PlayerSymbol.heartFilled));

        // Tap history row -> invokes onPlayOrTogglePlaylistEntry
        await tester.tap(find.byKey(const Key('radio_playlist_row_hist_1')));
        await tester.pumpAndSettle();
        expect(playCalls, equals(['hist_1']));

        // Generating row tap is safely ignored
        state.update([
          _sampleLive(key: 'now', isPlaying: false, isGenerating: true),
        ]);
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_playlist_row_now')));
        await tester.pump();
        expect(playCalls, equals(['hist_1']));
      },
    );

    testWidgets(
      'in-place sub-view navigation uses zero stacked sheets and handles system back & close',
      (tester) async {
        final navObserver = _CountingRouteObserver();
        final lyric = _lyric('l1', title: '夏夜微风');
        final draft = _lyric('d1', title: '未完草稿', inRadioPool: false);
        final fav = _fav('f1', title: '雨夜吉他', lyricId: 'l1');

        await tester.pumpWidget(
          _host(
            locale: const Locale('zh'),
            navigatorObservers: [navObserver],
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_playlist'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  stationPlaylist: [
                    _sampleLive(key: 'now'),
                    _sampleHistory(key: 'hist_1'),
                  ],
                  favorites: [fav],
                  lyrics: [lyric, draft],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onImportPoster: () {},
                  onCreateLyric: () {},
                  onDeleteLyric: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        expect(navObserver.depth, equals(1));
        await tester.tap(find.byKey(const Key('open_playlist')));
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(2));
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('radio_library_back_btn')), findsNothing);

        // Open Favorites sub-view in place (depth stays 2)
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(2));
        expect(find.byKey(const Key('radio_favorites_subview')), findsOneWidget);
        expect(find.byKey(const Key('radio_library_back_btn')), findsOneWidget);
        expect(find.text('雨夜吉他'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(
          find.byKey(const Key('radio_library_import_poster_btn')),
          findsOneWidget,
        );

        // Back button returns to playlist (depth stays 2)
        await tester.tap(find.byKey(const Key('radio_library_back_btn')));
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(2));
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );

        // Open Lyrics sub-view in place (depth stays 2)
        await tester.tap(
          find.byKey(const Key('radio_open_lyrics_subview_btn')),
        );
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(2));
        expect(find.byKey(const Key('radio_lyrics_subview')), findsOneWidget);
        expect(find.text(AppStrings.zh.radioWriteSongTitle), findsOneWidget);
        expect(
          find.byKey(const Key('radio_switch_instrumental_btn')),
          findsOneWidget,
        );

        // System back pops sub-view first before dismissing modal
        final sheetCtx = tester.element(
          find.byKey(const Key('radio_library_sheet')),
        );
        await Navigator.of(sheetCtx).maybePop();
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(2));
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );

        // Top-right close (✕) in a sub-view immediately dismisses the entire sheet
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byIcon(Icons.close_rounded));
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(1));
      },
    );

    testWidgets(
      'empty playlist renders quiet empty hint and cache note',
      (tester) async {
        await tester.pumpWidget(
          _host(
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_playlist'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.oatKhaki,
                  stationTitle: 'FM 95.2 · 晨光木吉他',
                  stationPlaylist: const [],
                  favorites: const [],
                  lyrics: const [],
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
        );

        await tester.tap(find.byKey(const Key('open_playlist')));
        await tester.pumpAndSettle();
        expect(find.text(AppStrings.zh.radioPlaylistEmptyHint), findsOneWidget);
        expect(find.text(AppStrings.zh.radioPlaylistCacheNote), findsOneWidget);
      },
    );

    testWidgets(
      'initialLyricFilterId opens filtered favorites sub-view without guillemets (including custom station names)',
      (tester) async {
        final lyric = _lyric('l1', title: '《夏夜微风》');
        final customStation = const FmStation(
          id: 'custom_1',
          frequencyMhz: 90.1,
          caption: 'warm ambient',
          bpm: 80,
          keyscale: 'C major',
          paletteIndex: 1,
          isBuiltIn: false,
          customName: '《私人电台》',
        );
        await tester.pumpWidget(
          _host(
            locale: const Locale('zh'),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_filtered'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  liveStationTitle: () => '   ',
                  stationPlaylist: [_sampleLive(key: 'now')],
                  stations: [customStation],
                  favorites: [
                    _fav(
                      'f1',
                      title: '命中歌词收藏',
                      presetId: 'custom_1',
                      lyricId: 'l1',
                    ),
                    _fav(
                      'f_empty',
                      title: '',
                      presetId: 'custom_1',
                      lyricId: 'l1',
                    ),
                    _fav('f2', title: '其他收藏', presetId: 'custom_1'),
                  ],
                  lyrics: [lyric],
                  initialLyricFilterId: 'l1',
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
        );

        await tester.tap(find.byKey(const Key('open_filtered')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_favorites_subview')), findsOneWidget);
        expect(
          find.byKey(const Key('radio_songs_filter_label')),
          findsOneWidget,
        );
        expect(find.text('命中歌词收藏'), findsOneWidget);
        expect(find.text('私人电台'), findsOneWidget);
        expect(find.text('其他收藏'), findsNothing);
        expect(find.textContaining('《'), findsNothing);

        // Whitespace liveStationTitle falls back to stationTitle
        await tester.tap(find.byKey(const Key('radio_library_back_btn')));
        await tester.pumpAndSettle();
        expect(find.text('FM 88.4 · 深夜钢琴'), findsOneWidget);
      },
    );

    testWidgets(
      'static mode heart toggle flips locally without fabricating fake favorites, and delete syncs back by favoriteId/canonicalId',
      (tester) async {
        final received = <StationPlaylistEntry>[];
        await tester.pumpWidget(
          _host(
            locale: const Locale('zh'),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_static'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  liveStationTitle: () => null,
                  stationPlaylist: [
                    _sampleLive(key: 'now', isFavorited: false),
                    _sampleHistory(
                      key: 'hist_fav',
                      title: '已收藏历史曲',
                      isFavorited: true,
                      source: StationPlaylistEntrySource.favorite,
                      favoriteId: 'real_fav_1',
                      canonicalId: 'canon_real_1',
                    ),
                  ],
                  favorites: [
                    _fav(
                      'real_fav_1',
                      title: '已收藏历史曲',
                      presetId: 'lofi_piano',
                      canonicalId: 'canon_real_1',
                    ),
                  ],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onTogglePlaylistEntryFavorite: (entry) async {
                    received.add(entry);
                    return true;
                  },
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_static')));
        await tester.pumpAndSettle();

        // null liveStationTitle falls back to stationTitle
        expect(find.text('FM 88.4 · 深夜钢琴'), findsOneWidget);

        // Favorite on static live row flips heart locally without fabricating a fake favorite in My Favorites count
        await tester.tap(find.byKey(const Key('radio_playlist_heart_now')));
        await tester.pumpAndSettle();
        expect(received, hasLength(1));
        expect(received.first.isFavorited, isFalse);
        expect(
          tester
              .widget<PlayerIcon>(
                find.descendant(
                  of: find.byKey(const Key('radio_playlist_heart_now')),
                  matching: find.byType(PlayerIcon),
                ),
              )
              .symbol,
          equals(PlayerSymbol.heartFilled),
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_open_favorites_subview_btn')),
            matching: find.text('1'),
          ),
          findsOneWidget,
        );

        // Second tap receives updated saved DTO and flips back to outline
        await tester.tap(find.byKey(const Key('radio_playlist_heart_now')));
        await tester.pumpAndSettle();
        expect(received, hasLength(2));
        expect(received[1].isFavorited, isTrue);
        expect(received[1].favoriteStatus, equals(TakeFavoriteStatus.saved));

        // Delete real_fav_1 in Favorites sub-view -> non-current favorite row removed from playlist
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_fav_delete_real_fav_1')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_library_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_playlist_row_hist_fav')), findsNothing);
      },
    );

    testWidgets(
      'liveStationPlaylist alone (without stationPlaylist) enables playlist mode',
      (tester) async {
        await tester.pumpWidget(
          _host(
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_live_only'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  liveStationPlaylist: () => [
                    _sampleLive(key: 'live_only', title: '《末班车》 #2'),
                  ],
                  lyrics: const [],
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
        );

        await tester.tap(find.byKey(const Key('open_live_only')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );
        expect(find.text('末班车 #2'), findsOneWidget);
        expect(find.text('《末班车》 #2'), findsNothing);
      },
    );

    testWidgets(
      'thrown callback errors are caught with distinct messages, cleared on retry, and view-scoped',
      (tester) async {
        var throwPlay = true;
        final delayedFav = Completer<bool>();
        var favCalls = 0;

        await tester.pumpWidget(
          _host(
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_err'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  stationPlaylist: [
                    _sampleLive(key: 'now'),
                    _sampleHistory(key: 'hist_1'),
                  ],
                  favorites: [_fav('f1', title: '《收藏曲目》 #1')],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onPlayOrTogglePlaylistEntry: (_) async {
                    if (throwPlay) throw StateError('play boom');
                    return true;
                  },
                  onTogglePlaylistEntryFavorite: (_) {
                    favCalls++;
                    return delayedFav.future;
                  },
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_err')));
        await tester.pumpAndSettle();

        // Thrown play error displays radioFavoritePlayFailed
        await tester.tap(find.byKey(const Key('radio_playlist_row_hist_1')));
        await tester.pumpAndSettle();
        expect(
          find.text(AppStrings.zh.radioFavoritePlayFailed),
          findsOneWidget,
        );

        // Retry play clears error banner
        throwPlay = false;
        await tester.tap(find.byKey(const Key('radio_playlist_row_hist_1')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_library_action_error')), findsNothing);

        // Trigger delayed favorite error, switch to Favorites sub-view before it fails
        await tester.tap(find.byKey(const Key('radio_playlist_heart_now')));
        await tester.pump();
        expect(favCalls, equals(1));
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        expect(find.text('收藏曲目 #1'), findsOneWidget);
        expect(find.text('《收藏曲目》 #1'), findsNothing);

        delayedFav.completeError(StateError('fav boom'));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_library_action_error')), findsNothing);

        await tester.tap(find.byKey(const Key('radio_library_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_library_action_error')), findsNothing);
      },
    );

    testWidgets(
      'legacy callers without playlist props keep classic two-tab view, pause size 21, and raw title',
      (tester) async {
        await tester.pumpWidget(
          _host(
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_legacy'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  favorites: [_fav('f1', title: '《经典收藏曲》')],
                  lyrics: [_lyric('l1')],
                  playingFavoriteId: 'f1',
                  playbackState: MusicPlaybackState.playing,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_legacy')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_tab_favorites')), findsOneWidget);
        expect(find.byKey(const Key('radio_tab_lyrics')), findsOneWidget);
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsNothing,
        );
        expect(find.byKey(const Key('radio_library_back_btn')), findsNothing);
        expect(find.text('《经典收藏曲》'), findsOneWidget);
        final pauseIcon = tester.widget<Icon>(
          find.descendant(
            of: find.byKey(const Key('radio_fav_play_f1')),
            matching: find.byIcon(Icons.pause_rounded),
          ),
        );
        expect(pauseIcon.size, equals(21));
      },
    );
  });

  group('Wave 9A E2E — InfinityFmCoordinator.openLibrarySheet() Integration', () {
    testWidgets(
      'defaults to current station playlist, toggles favorite in place, plays history row, toggles pause/resume, and navigates sub-views',
      (tester) async {
        final bridge = _PlaylistBridge(
          engineStatus: _musicReady(),
        );
        final histOld = _cached(
          'c_old',
          presetId: 'lofi_piano',
          title: '旧曲夜雨',
          seed: 101,
          createdAtMs: 1000,
          lastAccessedAtMs: 1000,
          lastPlayedAtMs: 1000,
          canonicalId: 'canon_c_old',
        );
        final histNew = _cached(
          'c_new',
          presetId: 'lofi_piano',
          title: '新曲窗台',
          seed: 102,
          createdAtMs: 2000,
          lastAccessedAtMs: 2000,
          lastPlayedAtMs: 2000,
          canonicalId: 'canon_c_new',
        );
        final otherStation = _cached(
          'c_other',
          presetId: 'rainy_jazz',
          title: '别台爵士',
          seed: 103,
          createdAtMs: 3000,
          lastAccessedAtMs: 3000,
          lastPlayedAtMs: 3000,
          canonicalId: 'canon_c_other',
        );
        bridge.musicSessionHistory = MusicSessionHistory(
          lastTrackId: histNew.id,
          lastPositionMs: 0,
          tracks: [histOld, histNew, otherStation],
        );

        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);
        final navObserver = _CountingRouteObserver();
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
          _host(
            locale: const Locale('zh'),
            languageController: lang,
            navigatorObservers: [navObserver],
            child: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return TextButton(
                  key: const Key('open_coord_lib'),
                  onPressed: () => unawaited(coordinator.openLibrarySheet()),
                  child: const Text('lib'),
                );
              },
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_coord_lib')));
        await tester.pumpAndSettle();

        // 1. Opens directly on current station playlist (lofi_piano), hiding other station tracks
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );
        expect(find.textContaining('FM 88.4'), findsOneWidget);
        expect(find.text('新曲窗台'), findsOneWidget);
        expect(find.text('旧曲夜雨'), findsOneWidget);
        expect(find.text('别台爵士'), findsNothing);
        final newY = tester.getTopLeft(find.text('新曲窗台')).dy;
        final oldY = tester.getTopLeft(find.text('旧曲夜雨')).dy;
        expect(newY, lessThan(oldY));

        // 2. Tap heart on cached row -> stays open as filled ♥, updates My Favorites badge to 1, appears in sub-view
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_open_favorites_subview_btn')),
            matching: find.text('0'),
          ),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('radio_playlist_heart_canon_c_new')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );
        expect(
          tester
              .widget<PlayerIcon>(
                find.descendant(
                  of: find.byKey(const Key('radio_playlist_heart_canon_c_new')),
                  matching: find.byType(PlayerIcon),
                ),
              )
              .symbol,
          equals(PlayerSymbol.heartFilled),
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_open_favorites_subview_btn')),
            matching: find.text('1'),
          ),
          findsOneWidget,
        );

        // Verify appears in ‹ 我的收藏 sub-view
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_favorites_subview')), findsOneWidget);
        expect(find.text('新曲窗台'), findsOneWidget);
        await tester.tap(find.byKey(const Key('radio_library_back_btn')));
        await tester.pumpAndSettle();

        // Tap filled heart again -> unfavorites cleanly back to outline ♡ and badge 0
        await tester.tap(find.byKey(const Key('radio_playlist_heart_canon_c_new')));
        await tester.pumpAndSettle();
        expect(
          tester
              .widget<PlayerIcon>(
                find.descendant(
                  of: find.byKey(const Key('radio_playlist_heart_canon_c_new')),
                  matching: find.byType(PlayerIcon),
                ),
              )
              .symbol,
          equals(PlayerSymbol.heart),
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_open_favorites_subview_btn')),
            matching: find.text('0'),
          ),
          findsOneWidget,
        );

        // 3. Tap history row -> plays it via controller.playOrToggleStationEntry -> pinned at Row 0
        await tester.tap(find.byKey(const Key('radio_playlist_row_canon_c_old')));
        await tester.pumpAndSettle();
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: histOld.id,
            positionMs: 1200,
            durationMs: histOld.durationMs,
          ),
        );
        await tester.pump();
        expect(ctrl.playingCachedId, equals(histOld.id));
        expect(
          tester
              .widget<Icon>(
                find.byKey(const Key('radio_playlist_leading_canon_c_old')),
              )
              .icon,
          equals(Icons.graphic_eq_rounded),
        );

        // Tap currently playing Row 0 -> toggles pause
        await tester.tap(find.byKey(const Key('radio_playlist_row_canon_c_old')));
        await tester.pumpAndSettle();
        expect(ctrl.state, equals(MusicPlaybackState.paused));
        expect(
          tester
              .widget<Icon>(
                find.byKey(const Key('radio_playlist_leading_canon_c_old')),
              )
              .icon,
          equals(Icons.pause_rounded),
        );

        // 4. Drill into Lyrics sub-view, system back returns to playlist, ✕ dismisses whole sheet
        await tester.tap(
          find.byKey(const Key('radio_open_lyrics_subview_btn')),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_lyrics_subview')), findsOneWidget);
        final sheetCtx = tester.element(
          find.byKey(const Key('radio_library_sheet')),
        );
        await Navigator.of(sheetCtx).maybePop();
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_station_playlist_view')),
          findsOneWidget,
        );
        await tester.tap(find.byIcon(Icons.close_rounded));
        await tester.pumpAndSettle();
        expect(navObserver.depth, equals(1));
      },
    );
  });

  group('Station Playlist Drawer — WCAG AA Contrast & 320dp × 1.35x 4-Locale', () {
    test(
      'all 8 Morandi palettes pass WCAG AA >= 4.5:1 on glass cards, active row, and dots',
      () {
        for (final pal in MorandiPalette.allPalettes) {
          final quickBg = _blend(
            pal.isLight
                ? Colors.white.withValues(alpha: 0.58)
                : Colors.white.withValues(alpha: 0.06),
            pal.sheetBackground,
          );
          final activeBg = _blend(
            pal.isLight
                ? Colors.white.withValues(alpha: 0.70)
                : Colors.white.withValues(alpha: 0.075),
            pal.sheetBackground,
          );

          expect(
            _contrastRatio(pal.ink, quickBg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: ink on quick-entry glass card',
          );
          expect(
            _contrastRatio(pal.iconMuted, quickBg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: iconMuted on quick-entry glass card',
          );
          expect(
            _contrastRatio(pal.ink, activeBg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: ink on active row',
          );
          expect(
            _contrastRatio(pal.iconMuted, activeBg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: iconMuted on active row',
          );
          expect(
            _contrastRatio(pal.accent, activeBg),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: accent on active row',
          );
          expect(
            _contrastRatio(pal.ink, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: ink on sheetBackground',
          );
          expect(
            _contrastRatio(pal.iconMuted, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: iconMuted on sheetBackground',
          );
          expect(
            _contrastRatio(pal.accent, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: accent on sheetBackground',
          );
          final vocalDot = _blend(
            pal.ink.withValues(alpha: 0.78),
            pal.sheetBackground,
          );
          expect(
            _contrastRatio(vocalDot, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: vocal leading dot on sheetBackground',
          );
          expect(
            _contrastRatio(pal.iconMuted, pal.sheetBackground),
            greaterThanOrEqualTo(4.5),
            reason: '${pal.key}: instrumental leading dot on sheetBackground',
          );
        }
      },
    );

    for (final locale in const [
      Locale('zh'),
      Locale('en'),
      Locale('es'),
      Locale('th'),
    ]) {
      testWidgets(
        '320dp @ 1.35x zero overflow across all 3 views (${locale.languageCode})',
        (tester) async {
          tester.view.physicalSize = const Size(320, 740);
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);

          final fav = _fav(
            'f1',
            title: 'Midnight Rain Acoustic Guitar',
            lyricId: 'l1',
          );
          final lyric = _lyric('l1', title: 'Summer Breeze Over Harbor');
          final draft = _lyric(
            'd1',
            title: 'Private Late Night Draft',
            inRadioPool: false,
          );

          await tester.pumpWidget(
            _host(
              locale: locale,
              size: const Size(320, 740),
              textScale: 1.35,
              child: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open_playlist'),
                  onPressed: () => showRadioStationLibrarySheet(
                    context: ctx,
                    palette: MorandiPalette.celadonPorcelain,
                    stationTitle: 'FM 98.6 · Focus Ambient Station',
                    stationPlaylist: [
                      _sampleLive(
                        key: 'now',
                        title: 'Long Playing Ambient Drift',
                        isPlaying: true,
                      ),
                      _sampleHistory(
                        key: 'hist_1',
                        title: 'Previous Song Name On Station',
                        isFavorited: true,
                        isVocal: true,
                      ),
                    ],
                    favorites: [fav],
                    lyrics: [lyric, draft],
                    playingFavoriteId: null,
                    onPlayFavorite: (_) {},
                    onDeleteFavorite: (_) async => true,
                    onShareFavorite: (_) {},
                    onImportPoster: () {},
                    onCreateLyric: () {},
                    onDeleteLyric: (_) async => true,
                    onSelectLyric: (_) {},
                    onSwitchToInstrumental: () {},
                    onPlayOrTogglePlaylistEntry: (_) async => true,
                    onTogglePlaylistEntryFavorite: (_) async => true,
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          );

          await tester.tap(find.byKey(const Key('open_playlist')));
          await tester.pumpAndSettle();
          expect(
            MediaQuery.textScalerOf(
              tester.element(find.byKey(const Key('radio_station_playlist_view'))),
            ).scale(10),
            equals(13.5),
          );
          expect(tester.takeException(), isNull);

          await tester.tap(
            find.byKey(const Key('radio_open_favorites_subview_btn')),
          );
          await tester.pumpAndSettle();
          expect(
            find.byKey(const Key('radio_favorites_subview')),
            findsOneWidget,
          );
          expect(
            MediaQuery.textScalerOf(
              tester.element(find.byKey(const Key('radio_favorites_subview'))),
            ).scale(10),
            equals(13.5),
          );
          expect(tester.takeException(), isNull);

          await tester.tap(find.byKey(const Key('radio_library_back_btn')));
          await tester.pumpAndSettle();
          await tester.tap(
            find.byKey(const Key('radio_open_lyrics_subview_btn')),
          );
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('radio_lyrics_subview')), findsOneWidget);
          expect(
            MediaQuery.textScalerOf(
              tester.element(find.byKey(const Key('radio_lyrics_subview'))),
            ).scale(10),
            equals(13.5),
          );
          expect(tester.takeException(), isNull);
        },
      );
    }
  });

  group('Station Playlist & Favorites — Created-At Timestamp (Wave 9B)', () {
    test('formatRadioCreatedAt formats local MM/DD HH:mm and guards invalid ms', () {
      final dt = DateTime(2026, 3, 5, 9, 7);
      expect(formatRadioCreatedAt(dt.millisecondsSinceEpoch), equals('03/05 09:07'));
      final dt2 = DateTime(2026, 12, 26, 14, 32);
      expect(formatRadioCreatedAt(dt2.millisecondsSinceEpoch), equals('12/26 14:32'));
      expect(formatRadioCreatedAt(0), isEmpty);
      expect(formatRadioCreatedAt(-1000), isEmpty);
      expect(formatRadioCreatedAt(9000000000000000), isEmpty);
    });

    test('playlistEntryCreatedAtMs picks earliest persisted timestamp and 0 for live', () {
      final tEarly = DateTime(2026, 12, 25, 22, 18).millisecondsSinceEpoch;
      final tLater = DateTime(2026, 12, 26, 14, 32).millisecondsSinceEpoch;
      final cached = _cached('c1', createdAtMs: tEarly);
      final fav = MusicFavorite(
        id: 'f1',
        title: '深夜钢琴',
        caption: 'piano',
        durationMs: 106000,
        sizeBytes: 1024000,
        createdAtMs: tLater,
        presetId: 'lofi_piano',
        seed: 7,
        bpm: 84,
      );
      final merged = StationPlaylistEntry(
        key: 'k_both',
        canonicalId: 'canon_k_both',
        source: StationPlaylistEntrySource.favorite,
        stationId: 'lofi_piano',
        title: '深夜钢琴',
        durationMs: 106000,
        bpm: 84,
        isVocal: false,
        isFavorited: true,
        cachedTrackId: cached.id,
        favoriteId: fav.id,
        cachedTrack: cached,
        favorite: fav,
      );
      expect(playlistEntryCreatedAtMs(merged), equals(tEarly));
      expect(playlistEntryCreatedAtMs(_sampleLive()), equals(0));
    });

    testWidgets(
      'displays MM/DD HH:mm uniformly across station playlist, favorites, and recent cache',
      (tester) async {
        final t1 = DateTime(2026, 12, 26, 14, 32).millisecondsSinceEpoch;
        final t2 = DateTime(2026, 12, 25, 22, 18).millisecondsSinceEpoch;
        final t3 = DateTime(2026, 12, 24, 8, 5).millisecondsSinceEpoch;
        final cached = _cached('c_hist', title: '雨后微光', createdAtMs: t1);
        final fav = MusicFavorite(
          id: 'f_hist',
          title: '晨光吉他曲',
          caption: 'guitar',
          durationMs: 128000,
          sizeBytes: 2048000,
          createdAtMs: t2,
          presetId: 'morning_folk',
          seed: 42,
          bpm: 102,
          canonicalId: 'canon_f_hist',
        );
        final recent = _cached(
          'c_recent',
          presetId: 'lofi_piano',
          title: '午夜琴键',
          createdAtMs: t3,
          canonicalId: 'canon_c_recent',
        );

        await tester.pumpWidget(
          _host(
            size: const Size(390, 844),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_playlist'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  stationPlaylist: [
                    _sampleLive(key: 'now', title: '实时钢琴即兴', isPlaying: true),
                    StationPlaylistEntry(
                      key: 'hist_cached',
                      canonicalId: 'canon_c_hist',
                      source: StationPlaylistEntrySource.cached,
                      stationId: 'lofi_piano',
                      title: '雨后微光',
                      durationMs: 106000,
                      bpm: 84,
                      isVocal: false,
                      cachedTrackId: cached.id,
                      cachedTrack: cached,
                    ),
                    StationPlaylistEntry(
                      key: 'hist_fav',
                      canonicalId: 'canon_f_hist',
                      source: StationPlaylistEntrySource.favorite,
                      stationId: 'lofi_piano',
                      title: '晨光吉他曲',
                      durationMs: 128000,
                      bpm: 102,
                      isVocal: false,
                      isFavorited: true,
                      favoriteStatus: TakeFavoriteStatus.saved,
                      favoriteId: fav.id,
                      favorite: fav,
                    ),
                  ],
                  favorites: [fav],
                  recentTracks: [recent],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onShareFavorite: (_) {},
                  onImportPoster: () {},
                  onPlayCachedTrack: (_) {},
                  onPromoteCachedToFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onPlayOrTogglePlaylistEntry: (_) async => true,
                  onTogglePlaylistEntryFavorite: (_) async => true,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_playlist')));
        await tester.pumpAndSettle();

        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('radio_playlist_meta_now')),
              )
              .data,
          equals('03:05 · 刚刚'),
        );
        expect(
          find.byKey(const Key('radio_playlist_meta_hist_cached')),
          findsOneWidget,
        );
        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('radio_playlist_meta_hist_cached')),
              )
              .data,
          equals('01:46 · 12/26 14:32'),
        );
        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('radio_playlist_meta_hist_fav')),
              )
              .data,
          equals('02:08 · 12/25 22:18'),
        );
        expect(find.textContaining('BPM'), findsNothing);
        expect(tester.binding.hasScheduledFrame, isFalse);

        // Drill into My Favorites and verify unified MM/DD HH:mm on favorites & recent cache (no BPM).
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_fav_play_f_hist')),
            matching: find.text('FM 95.2 · 02:08 · 12/25 22:18'),
          ),
          findsOneWidget,
        );
        expect(find.textContaining('BPM'), findsNothing);

        await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
        await tester.pumpAndSettle();
        expect(
          find.descendant(
            of: find.byKey(const Key('radio_recent_play_c_recent')),
            matching: find.text('FM 88.4 · 01:30 · 12/24 08:05'),
          ),
          findsOneWidget,
        );
        expect(find.textContaining('BPM'), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'keeps earliest createdAtMs consistent across Station Playlist & Favorites (including multi-cache & fav.createdAtMs == 0 fallback)',
      (tester) async {
        final tEarliest = DateTime(2026, 12, 25, 10, 0).millisecondsSinceEpoch;
        final tMidCache = DateTime(2026, 12, 25, 11, 0).millisecondsSinceEpoch;
        final tLater = DateTime(2026, 12, 26, 12, 0).millisecondsSinceEpoch;
        final tFallback = DateTime(2026, 12, 24, 8, 5).millisecondsSinceEpoch;

        final cachedOldest = _cached(
          'c_shared_old',
          presetId: 'lofi_piano',
          title: '雨夜钢琴',
          createdAtMs: tEarliest,
          canonicalId: 'canon_shared',
        );
        final cachedNewer = _cached(
          'c_shared_new',
          presetId: 'lofi_piano',
          title: '雨夜钢琴',
          createdAtMs: tMidCache,
          canonicalId: 'canon_shared',
        );
        final favLater = MusicFavorite(
          id: 'f_shared',
          title: '雨夜钢琴',
          caption: 'piano',
          durationMs: 90000,
          sizeBytes: 1024000,
          createdAtMs: tLater,
          presetId: 'lofi_piano',
          seed: 10,
          bpm: 84,
          canonicalId: 'canon_shared',
        );
        final cachedZero = _cached(
          'c_zero',
          presetId: 'lofi_piano',
          title: '旧磁带',
          createdAtMs: tFallback,
          canonicalId: 'canon_zero',
        );
        final favZero = MusicFavorite(
          id: 'f_zero',
          title: '旧磁带',
          caption: 'tape',
          durationMs: 90000,
          sizeBytes: 1024000,
          createdAtMs: 0,
          presetId: 'lofi_piano',
          seed: 11,
          bpm: 84,
          canonicalId: 'canon_zero',
        );

        await tester.pumpWidget(
          _host(
            size: const Size(390, 844),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_consistency'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  stationPlaylist: [
                    // Simulates buildStationPlaylist keeping the actively-playing
                    // newer cache (11:00) on the merged entry while an older
                    // duplicate cache (10:00) still exists in recentTracks.
                    StationPlaylistEntry(
                      key: 'canon_shared',
                      canonicalId: 'canon_shared',
                      source: StationPlaylistEntrySource.favorite,
                      stationId: 'lofi_piano',
                      title: '雨夜钢琴',
                      durationMs: 90000,
                      bpm: 84,
                      isVocal: false,
                      isCurrent: true,
                      isPlaying: true,
                      isFavorited: true,
                      favoriteStatus: TakeFavoriteStatus.saved,
                      favoriteId: favLater.id,
                      cachedTrackId: cachedNewer.id,
                      favorite: favLater,
                      cachedTrack: cachedNewer,
                    ),
                  ],
                  favorites: [favLater, favZero],
                  recentTracks: [cachedNewer, cachedOldest, cachedZero],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onPlayOrTogglePlaylistEntry: (_) async => true,
                  onTogglePlaylistEntryFavorite: (_) async => true,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_consistency')));
        await tester.pumpAndSettle();

        expect(
          tester
              .widget<Text>(find.byKey(const Key('radio_playlist_meta_canon_shared')))
              .data,
          equals('01:30 · 12/25 10:00'),
        );

        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();

        expect(
          tester
              .widget<Text>(find.byKey(const Key('radio_fav_meta_f_shared')))
              .data,
          equals('FM 88.4 · 01:30 · 12/25 10:00'),
        );
        expect(
          tester
              .widget<Text>(find.byKey(const Key('radio_fav_meta_f_zero')))
              .data,
          equals('FM 88.4 · 01:30 · 12/24 08:05'),
        );
      },
    );

    testWidgets(
      'playlist mode omits BPM even for deleted custom station favorites and recent tracks',
      (tester) async {
        final tFav = DateTime(2026, 12, 25, 22, 18).millisecondsSinceEpoch;
        final tRec = DateTime(2026, 12, 24, 8, 5).millisecondsSinceEpoch;
        final deletedFav = MusicFavorite(
          id: 'f_del_station',
          title: '雨夜茶屋',
          caption: 'warm cello',
          durationMs: 106000,
          sizeBytes: 2048000,
          createdAtMs: tFav,
          presetId: 'fm_deleted_999',
          seed: 42,
          bpm: 78,
          canonicalId: 'canon_f_del_station',
        );
        final deletedRecent = _cached(
          'c_del_station',
          presetId: 'fm_deleted_999',
          title: '旧电台余韵',
          createdAtMs: tRec,
          canonicalId: 'canon_c_del_station',
        );

        await tester.pumpWidget(
          _host(
            size: const Size(390, 844),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_deleted_station_playlist_mode'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationTitle: 'FM 88.4 · 深夜钢琴',
                  stationPlaylist: const [],
                  favorites: [deletedFav],
                  recentTracks: [deletedRecent],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onPlayCachedTrack: (_) {},
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onPlayOrTogglePlaylistEntry: (_) async => true,
                  onTogglePlaylistEntryFavorite: (_) async => true,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(
          find.byKey(const Key('open_deleted_station_playlist_mode')),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();

        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('radio_fav_meta_f_del_station')),
              )
              .data,
          equals('01:46 · 12/25 22:18'),
        );
        expect(find.textContaining('BPM'), findsNothing);

        await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
        await tester.pumpAndSettle();
        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('radio_recent_meta_c_del_station')),
              )
              .data,
          equals('01:30 · 12/24 08:05'),
        );
        expect(find.textContaining('BPM'), findsNothing);
      },
    );

    testWidgets(
      'legacy mode retains both FM and BPM on recent cache rows with createdAtMs',
      (tester) async {
        final t = DateTime(2026, 12, 24, 8, 5).millisecondsSinceEpoch;
        final recent = _cached(
          'c_leg',
          presetId: 'lofi_piano',
          title: '旧磁带',
          createdAtMs: t,
          canonicalId: 'canon_c_leg',
        );

        await tester.pumpWidget(
          _host(
            size: const Size(390, 844),
            child: Builder(
              builder: (ctx) => TextButton(
                key: const Key('open_legacy_recent'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  favorites: const [],
                  recentTracks: [recent],
                  lyrics: const [],
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onPlayCachedTrack: (_) {},
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                ),
                child: const Text('open'),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_legacy_recent')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
        await tester.pumpAndSettle();

        expect(
          find.descendant(
            of: find.byKey(const Key('radio_recent_play_c_leg')),
            matching: find.text('FM 88.4 · 84 BPM · 01:30 · 12/24 08:05'),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'compact Favorites & Recent rows support ActivateIntent, deduplicate title semantics, and never clip timestamps at 320dp @ 1.35x',
      (tester) async {
        final tFav = DateTime(2026, 12, 25, 22, 18).millisecondsSinceEpoch;
        final tHist = DateTime(2026, 12, 26, 14, 32).millisecondsSinceEpoch;
        final lyric = _lyric('lyr_1', title: '末班车');
        final favVocal = MusicFavorite(
          id: 'f_3btn',
          title: '末班车 #2',
          caption: 'ballad',
          durationMs: 106000,
          sizeBytes: 3100000,
          createdAtMs: tFav,
          presetId: 'indie_vocal',
          seed: 77,
          bpm: 96,
          lyricId: lyric.id,
          isVocal: true,
          canonicalId: 'canon_f_3btn',
        );
        final cached = _cached(
          'c_320',
          presetId: 'lofi_piano',
          title: '午夜琴键',
          createdAtMs: tHist,
          canonicalId: 'canon_c_320',
        );
        final playedFavs = <String>[];
        final playedCached = <String>[];

        final semHandle = tester.ensureSemantics();
        tester.view.physicalSize = const Size(320, 640);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);
        try {
          await tester.pumpWidget(
            _host(
              size: const Size(320, 640),
              textScale: 1.35,
              child: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open_320_ts'),
                  onPressed: () => showRadioStationLibrarySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    stationTitle: 'FM 88.4 · 深夜钢琴',
                    stationPlaylist: [
                      _sampleLive(key: 'now', title: '末班车', isPlaying: true),
                      StationPlaylistEntry(
                        key: 'hist_ts',
                        canonicalId: cached.canonicalId,
                        source: StationPlaylistEntrySource.cached,
                        stationId: 'lofi_piano',
                        title: cached.title,
                        durationMs: cached.durationMs,
                        bpm: cached.bpm,
                        isVocal: false,
                        cachedTrackId: cached.id,
                        cachedTrack: cached,
                      ),
                    ],
                    favorites: [favVocal],
                    recentTracks: [cached],
                    lyrics: [lyric],
                    playingFavoriteId: null,
                    onPlayFavorite: playedFavs.add,
                    onDeleteFavorite: (_) async => true,
                    onShareFavorite: (_) {},
                    onImportPoster: () {},
                    onPlayCachedTrack: playedCached.add,
                    onPromoteCachedToFavorite: (_) async => true,
                    onSelectLyric: (_) {},
                    onSwitchToInstrumental: () {},
                    onPlayOrTogglePlaylistEntry: (_) async => true,
                    onTogglePlaylistEntryFavorite: (_) async => true,
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          );

          await tester.tap(find.byKey(const Key('open_320_ts')));
          await tester.pumpAndSettle();

          expect(
            tester.getSize(find.byKey(const Key('radio_library_sheet'))).width,
            lessThanOrEqualTo(320.0),
          );

          final histPara = tester.renderObject<RenderParagraph>(
            find.byKey(const Key('radio_playlist_meta_hist_ts')),
          );
          expect(histPara.didExceedMaxLines, isFalse);

          await tester.tap(
            find.byKey(const Key('radio_open_favorites_subview_btn')),
          );
          await tester.pumpAndSettle();

          // 3-button vocal favorite (FM 107.4 + Pin + Share + Delete) never clips timestamp.
          final favPara = tester.renderObject<RenderParagraph>(
            find.byKey(const Key('radio_fav_meta_f_3btn')),
          );
          expect(favPara.didExceedMaxLines, isFalse);

          // Keyboard ActivateIntent works on favorite row and title is not read twice.
          final favRowFinder = find.byKey(const Key('radio_fav_play_f_3btn'));
          final favSemantics = tester.getSemantics(favRowFinder);
          expect(
            RegExp('末班车 #2').allMatches(favSemantics.label).length,
            equals(1),
          );
          Actions.invoke(tester.element(favRowFinder), const ActivateIntent());
          await tester.pump();
          expect(playedFavs, equals(['f_3btn']));

          // Expand recent cache and verify timestamp is not clipped & ActivateIntent works.
          await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
          await tester.pumpAndSettle();
          final recentPara = tester.renderObject<RenderParagraph>(
            find.byKey(const Key('radio_recent_meta_c_320')),
          );
          expect(recentPara.didExceedMaxLines, isFalse);

          final recentRowFinder = find.byKey(const Key('radio_recent_play_c_320'));
          Actions.invoke(
            tester.element(recentRowFinder),
            const ActivateIntent(),
          );
          await tester.pump();
          expect(playedCached, equals(['c_320']));
          expect(tester.takeException(), isNull);
        } finally {
          semHandle.dispose();
        }
      },
    );
  });
}

class _CountingRouteObserver extends NavigatorObserver {
  int depth = 0;

  @override
  void didPush(Route<dynamic> route, Route<dynamic>? previousRoute) {
    depth++;
  }

  @override
  void didPop(Route<dynamic> route, Route<dynamic>? previousRoute) {
    depth--;
  }

  @override
  void didRemove(Route<dynamic> route, Route<dynamic>? previousRoute) {
    depth--;
  }
}
