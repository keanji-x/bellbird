import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_voice_platform_bridge.dart';

class _PlaylistBridge extends FakeVoicePlatformBridge {
  final List<({String id, int startPositionMs, bool continuousRadio})>
  cachedCalls = [];
  final List<({String? expectedSegmentId, bool fullSegment, String title})>
  saveCalls = [];
  String nextSaveCode = 'OK';
  bool nextSaveOk = true;
  bool nextRenderToCacheOk = true;

  @override
  Future<({bool ok, String code})> musicPlayCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool continuousRadio = false,
  }) async {
    cachedCalls.add((
      id: id,
      startPositionMs: startPositionMs,
      continuousRadio: continuousRadio,
    ));
    return super.musicPlayCachedTrack(
      id,
      startPositionMs: startPositionMs,
      continuousRadio: continuousRadio,
    );
  }

  @override
  Future<
    ({
      bool ok,
      String code,
      String jobId,
      String segmentId,
      int sessionEpoch,
    })
  >
  musicRenderToCache({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
    String? jobId,
    int sessionEpoch = 0,
  }) async => (
    ok: nextRenderToCacheOk,
    code: nextRenderToCacheOk ? 'OK' : 'BUSY',
    jobId: jobId ?? 'job_1',
    segmentId: segmentId,
    sessionEpoch: sessionEpoch,
  );

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicPromoteCachedToFavorite(String id) async {
    musicPromotedCachedIds.add(id);
    final match = musicSessionHistory.tracks
        .where((t) => t.id == id)
        .firstOrNull;
    if (match == null) return (ok: false, code: 'NOT_FOUND', favorite: null);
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
      canonicalId: match.canonicalId,
    );
    musicFavorites = [fav, ...musicFavorites];
    return (ok: true, code: 'OK', favorite: fav);
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
    int? lyricRevision,
    bool fullSegment = false,
    String? expectedSegmentId,
  }) async {
    saveCalls.add((
      expectedSegmentId: expectedSegmentId,
      fullSegment: fullSegment,
      title: title,
    ));
    if (!nextSaveOk) {
      return (ok: false, code: nextSaveCode, favorite: null);
    }
    final fav = MusicFavorite(
      id: 'fav_saved_${saveCalls.length}',
      title: title,
      presetId: presetId,
      seed: seed,
      bpm: bpm,
      caption: caption,
      durationMs: 29440,
      sizeBytes: 2048,
      createdAtMs: 5000 + saveCalls.length,
      lyricId: lyricId,
      lyricRevision: lyricId != null ? lyricRevision : null,
      canonicalId: computeCanonicalTrackId(
        presetId: presetId,
        seed: seed,
        lyricId: lyricId,
      ),
    );
    musicFavorites = [fav, ...musicFavorites];
    return (ok: true, code: 'OK', favorite: fav);
  }
}

MusicFavorite _fav({
  required String id,
  String station = 'lofi_piano',
  String title = 'Fav Title',
  String canonicalId = '',
  int durationMs = 29440,
  int? bpm = 84,
  String? lyricId,
  bool? isVocal,
  int createdAtMs = 100,
  int lastPlayedAtMs = 0,
}) => MusicFavorite(
  id: id,
  title: title,
  presetId: station,
  seed: 1,
  bpm: bpm,
  caption: 'warm piano',
  durationMs: durationMs,
  sizeBytes: 1024,
  createdAtMs: createdAtMs,
  lyricId: lyricId,
  isVocal: isVocal,
  canonicalId: canonicalId,
  stats: MusicTrackStats(lastPlayedAtMs: lastPlayedAtMs),
);

MusicCachedTrack _cached({
  required String id,
  String station = 'lofi_piano',
  String title = 'Cached Title',
  String canonicalId = '',
  int durationMs = 29440,
  int? bpm = 88,
  String? lyricId,
  bool isVocal = false,
  int createdAtMs = 100,
  int lastAccessedAtMs = 0,
  int lastPlayedAtMs = 0,
}) => MusicCachedTrack(
  id: id,
  title: title,
  presetId: station,
  seed: 1,
  bpm: bpm,
  caption: 'warm piano',
  durationMs: durationMs,
  sizeBytes: 1024,
  createdAtMs: createdAtMs,
  lastAccessedAtMs: lastAccessedAtMs,
  lyricId: lyricId,
  isVocal: isVocal,
  canonicalId: canonicalId,
  stats: MusicTrackStats(lastPlayedAtMs: lastPlayedAtMs),
);

void main() {
  group('buildStationPlaylist', () {
    test('filters by station and merges matching favorite + cached rows', () {
      final list = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [
          _fav(
            id: 'f1',
            title: '   ',
            canonicalId: 'cid_shared',
            durationMs: 0,
            bpm: null,
            lyricId: null,
            isVocal: null,
            createdAtMs: 100,
            lastPlayedAtMs: 200,
          ),
          _fav(id: 'f_other', station: 'city_pop', canonicalId: 'cid_other'),
        ],
        recentTracks: [
          _cached(
            id: 'c1',
            title: '../Rainy_Night\nLoop',
            canonicalId: 'cid_shared',
            durationMs: 48640,
            bpm: 92,
            lyricId: 'lyr_1',
            isVocal: true,
            createdAtMs: 150,
            lastAccessedAtMs: 400,
            lastPlayedAtMs: 900,
          ),
          _cached(
            id: 'c_other',
            station: 'rainy_jazz',
            canonicalId: 'cid_jazz',
          ),
        ],
        isUnplayedCached: (_) => false,
      );

      expect(list, hasLength(1));
      final merged = list.single;
      expect(merged.key, 'cid_shared');
      expect(merged.source, StationPlaylistEntrySource.favorite);
      expect(merged.favoriteId, 'f1');
      expect(merged.cachedTrackId, 'c1');
      expect(merged.favorite, isNotNull);
      expect(merged.cachedTrack, isNotNull);
      expect(merged.isFavorited, isTrue);
      expect(merged.favoriteStatus, TakeFavoriteStatus.saved);
      expect(merged.title, sanitizeFavoriteTitle('../Rainy_Night\nLoop'));
      expect(merged.title.contains('/'), isFalse);
      expect(merged.durationMs, 48640);
      expect(merged.formattedDuration, '00:48');
      expect(merged.bpm, 92);
      expect(merged.lyricId, 'lyr_1');
      expect(merged.isVocal, isTrue);
      expect(merged.lastPlayedAtMs, 900);
    });

    test('hides unplayed fresh tracks unless currently playing and keeps empty canonicalIds separate', () {
      final list = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [_fav(id: 'f1', canonicalId: '', lastPlayedAtMs: 300)],
        recentTracks: [
          _cached(id: 'c_hidden', canonicalId: 'cid_h', lastPlayedAtMs: 800),
          _cached(id: 'c_playing', canonicalId: 'cid_p', lastPlayedAtMs: 100),
          _cached(id: 'c_empty', canonicalId: '', lastPlayedAtMs: 200),
        ],
        isUnplayedCached: (id) => id == 'c_hidden' || id == 'c_playing',
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        playingCachedId: 'c_playing',
        activeIsPlaying: true,
        activeFavoriteStatus: TakeFavoriteStatus.saving,
      );

      expect(list.map((e) => e.key), ['cid_p', 'f1', 'c_empty']);
      expect(list[0].isCurrent, isTrue);
      expect(list[0].isPlaying, isTrue);
      expect(list[0].favoriteStatus, TakeFavoriteStatus.saving);
      expect(list[0].isFavorited, isFalse);
      expect(list[1].source, StationPlaylistEntrySource.favorite);
      expect(list[2].source, StationPlaylistEntrySource.cached);
    });

    test('pins unmatched live track at index 0 and respects cross-station & benchmark guards', () {
      final live = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [_fav(id: 'f1', canonicalId: 'cid_1', lastPlayedAtMs: 500)],
        recentTracks: const [],
        isUnplayedCached: (_) => false,
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        activeSegmentId: 'seg_live_1',
        activeTitle: '  Morning Draft  ',
        activeDurationMs: 58240,
        activeBpm: 84,
        activeLyricId: 'lyr_m',
        activeIsVocal: true,
        activeIsGenerating: true,
        activeFavoriteStatus: TakeFavoriteStatus.pendingEof,
      );
      expect(live.first.source, StationPlaylistEntrySource.live);
      expect(live.first.key, 'live_seg_live_1');
      expect(live.first.liveSegmentId, 'seg_live_1');
      expect(live.first.title, 'Morning Draft');
      expect(live.first.isCurrent, isTrue);
      expect(live.first.isGenerating, isTrue);
      expect(live.first.favoriteStatus, TakeFavoriteStatus.pendingEof);
      expect(live.first.isFavorited, isFalse);
      expect(live.first.lastPlayedAtMs, 0);

      final crossStation = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [_fav(id: 'f1', canonicalId: 'cid_1', lastPlayedAtMs: 500)],
        recentTracks: const [],
        isUnplayedCached: (_) => false,
        hasActiveTrack: true,
        activeStationId: 'city_pop',
        playingFavoriteId: 'f_city',
        activeIsPlaying: true,
      );
      expect(crossStation.every((e) => !e.isCurrent), isTrue);

      final bench = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [_fav(id: 'f1', canonicalId: 'cid_1', lastPlayedAtMs: 500)],
        recentTracks: const [],
        isUnplayedCached: (_) => false,
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        isBenchmarkActive: true,
        playingFavoriteId: 'f1',
        activeIsPlaying: true,
      );
      expect(bench.single.isCurrent, isFalse);
    });

    test('matches current entry by priority and sorts non-current deterministically', () {
      final list = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [
          _fav(id: 'f_old', canonicalId: 'cid_b', createdAtMs: 50, lastPlayedAtMs: 100),
          _fav(id: 'f_tie_b', canonicalId: 'cid_z', createdAtMs: 200, lastPlayedAtMs: 500),
          _fav(id: 'f_tie_a', canonicalId: 'cid_a', createdAtMs: 200, lastPlayedAtMs: 500),
          _fav(id: 'f_new_create', canonicalId: 'cid_c', createdAtMs: 300, lastPlayedAtMs: 500),
        ],
        recentTracks: const [],
        isUnplayedCached: (_) => false,
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        playingFavoriteId: 'f_old',
        activeCanonicalId: 'cid_z',
        activeIsPlaying: true,
        activeFavoriteStatus: TakeFavoriteStatus.failed,
      );
      expect(list.map((e) => e.favoriteId), ['f_old', 'f_new_create', 'f_tie_a', 'f_tie_b']);
      expect(list.first.favoriteStatus, TakeFavoriteStatus.saved);
      expect(list.first.isFavorited, isTrue);
    });
  });

  group('MusicRadioController station playlist API', () {
    test('stationPlaylistEntries hides cross-station active favorite even with resumeRadioAfter', () async {
      final fake = _PlaylistBridge()
        ..musicFavorites = [
          _fav(id: 'f_lofi', station: 'lofi_piano', canonicalId: 'cid_lofi', lastPlayedAtMs: 10),
          _fav(id: 'f_city', station: 'city_pop', canonicalId: 'cid_city', lastPlayedAtMs: 20),
        ];
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final cityEntry = ctrl.stationPlaylistEntries('city_pop').single;
      expect(await ctrl.playOrToggleStationEntry(cityEntry), isTrue);
      expect(fake.musicPlayedFavoriteDetails.last.continuousRadio, isTrue);

      final lofiList = ctrl.stationPlaylistEntries('lofi_piano');
      expect(lofiList.every((e) => !e.isCurrent), isTrue);

      final cityAfter = ctrl.stationPlaylistEntries('city_pop');
      expect(cityAfter.single.isCurrent, isTrue);
      expect(cityAfter.single.isPlaying, isTrue);

      // Second tap on active favorite toggles pause/resume instead of restarting.
      final playsBefore = fake.musicPlayedFavoriteIds.length;
      expect(await ctrl.playOrToggleStationEntry(cityAfter.single), isTrue);
      expect(fake.musicPauseCount, 1);
      expect(fake.musicPlayedFavoriteIds.length, playsBefore);
    });

    test('playOrToggleCachedTrack and playOrToggleStationEntry handle play, pause, generating no-op, and stale fail-fast', () async {
      final fake = _PlaylistBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cached(id: 'c1', canonicalId: 'cid_c1', lastPlayedAtMs: 100)],
        );
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      expect(await ctrl.playOrToggleCachedTrack('   '), isFalse);
      expect(await ctrl.playOrToggleCachedTrack('c1'), isTrue);
      expect(fake.cachedCalls.last.continuousRadio, isTrue);
      expect(ctrl.isPlaying, isTrue);

      expect(await ctrl.playOrToggleCachedTrack('c1'), isTrue);
      expect(fake.musicPauseCount, 1);
      expect(ctrl.isPaused, isTrue);

      expect(await ctrl.playOrToggleCachedTrack('c1'), isTrue);
      expect(fake.musicResumeCount, 1);
      expect(ctrl.isPlaying, isTrue);

      // Fresh generating segment: tapping live entry is a no-op returning true.
      await ctrl.skipNext();
      final genSeg = ctrl.segmentId;
      final liveEntry = ctrl.stationPlaylistEntries().first;
      expect(liveEntry.source, StationPlaylistEntrySource.live);
      expect(liveEntry.isGenerating, isTrue);
      final stopsBefore = fake.musicStopCount;
      expect(await ctrl.playOrToggleStationEntry(liveEntry), isTrue);
      expect(fake.musicStopCount, stopsBefore);

      // Stale live entry fails fast after stop.
      await ctrl.stop();
      expect(genSeg, isNotEmpty);
      expect(await ctrl.playOrToggleStationEntry(liveEntry), isFalse);
    });

    test('toggleStationEntryFavorite promotes cached, unfavorites idempotently, handles live pendingEof and stale entries', () async {
      final fake = _PlaylistBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cached(id: 'c1', canonicalId: 'cid_c1', lastPlayedAtMs: 100)],
        );
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final cachedEntry = ctrl.stationPlaylistEntries().single;
      expect(await ctrl.toggleStationEntryFavorite(cachedEntry), isTrue);
      expect(fake.musicPromotedCachedIds, ['c1']);

      // Re-tap stale cached entry (favoriteId still null, matches live fav by canonicalId) idempotently unfavorites!
      final afterPromote = ctrl.stationPlaylistEntries().single;
      expect(afterPromote.isFavorited, isTrue);
      expect(await ctrl.toggleStationEntryFavorite(cachedEntry), isTrue);
      expect(fake.musicDeletedFavoriteIds, [afterPromote.favoriteId]);
      expect(ctrl.favorites, isEmpty);

      // Live track pendingEof path (on cold station so it generates live).
      fake.nextSaveOk = false;
      fake.nextSaveCode = 'NOT_READY';
      await ctrl.selectStation('city_pop', startImmediately: true);
      final liveEntry = ctrl.stationPlaylistEntries('city_pop').first;
      expect(liveEntry.source, StationPlaylistEntrySource.live);
      expect(await ctrl.toggleStationEntryFavorite(liveEntry), isTrue);
      expect(
        ctrl.stationPlaylistEntries('city_pop').first.favoriteStatus,
        TakeFavoriteStatus.pendingEof,
      );

      // Duplicate tap after live save unfavorites via canonicalId lookup.
      fake.nextSaveOk = true;
      fake.nextSaveCode = 'OK';
      final savedTake = ctrl.activeTake!;
      expect(await ctrl.requestFavoriteTake(savedTake.takeId), TakeFavoriteStatus.saved);
      final savedLive = ctrl.stationPlaylistEntries('city_pop').first;
      expect(savedLive.isFavorited, isTrue);
      expect(await ctrl.toggleStationEntryFavorite(savedLive), isTrue);
      expect(ctrl.favorites, isEmpty);

      // Stale live entry returns false after stopping.
      await ctrl.stop();
      expect(await ctrl.toggleStationEntryFavorite(liveEntry), isFalse);
    });
  });
}
