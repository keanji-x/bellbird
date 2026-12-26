import 'dart:async';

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
  bool failNextCachedOpen = false;
  int bgCacheStarts = 0;
  final List<({String jobId, String segId, String presetId, int epoch})> bgJobs = [];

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
    if (failNextCachedOpen) {
      failNextCachedOpen = false;
      return (ok: false, code: 'NOT_FOUND');
    }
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
  }) async {
    bgCacheStarts++;
    final jid = jobId ?? 'job_$bgCacheStarts';
    bgJobs.add((jobId: jid, segId: segmentId, presetId: presetId, epoch: sessionEpoch));
    return (
      ok: nextRenderToCacheOk,
      code: nextRenderToCacheOk ? 'OK' : 'BUSY',
      jobId: jid,
      segmentId: segmentId,
      sessionEpoch: sessionEpoch,
    );
  }

  bool removeCachedOnPromote = false;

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
    if (removeCachedOnPromote) {
      musicSessionHistory = MusicSessionHistory(
        lastTrackId: musicSessionHistory.lastTrackId == id
            ? null
            : musicSessionHistory.lastTrackId,
        lastPositionMs: musicSessionHistory.lastPositionMs,
        tracks: musicSessionHistory.tracks
            .where((t) => t.id != id)
            .toList(growable: false),
      );
    }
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

    test('transitively merges favorite and cached entries without duplicates or dropping playingCachedId', () {
      final transitive = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [
          _fav(id: 'f1', canonicalId: 'cid_a', title: 'Fav A', lastPlayedAtMs: 300),
          _fav(id: 'c_shared', canonicalId: '', title: 'Fav Shared', lastPlayedAtMs: 200),
        ],
        recentTracks: [
          _cached(id: 'c_shared', canonicalId: 'cid_a', title: 'Cached Shared', lastPlayedAtMs: 500),
          _cached(id: 'c_old_play', canonicalId: 'cid_p', title: 'Playing Old', lastPlayedAtMs: 100),
          _cached(id: 'c_new', canonicalId: 'cid_p', title: 'Newer Dup', lastPlayedAtMs: 900),
        ],
        isUnplayedCached: (id) => id == 'c_old_play',
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        playingCachedId: 'c_old_play',
        activeIsPlaying: true,
      );
      expect(transitive, hasLength(2));
      expect(transitive[0].cachedTrackId, 'c_old_play');
      expect(transitive[0].isCurrent, isTrue);
      expect(transitive[0].isPlaying, isTrue);
      expect(transitive[1].source, StationPlaylistEntrySource.favorite);
      expect(transitive[1].favoriteId, 'f1');
      expect(transitive[1].cachedTrackId, 'c_shared');
      expect(transitive[1].canonicalId, 'cid_a');

      final favWithTwoCached = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [_fav(id: 'f_p', canonicalId: 'cid_p', lastPlayedAtMs: 50)],
        recentTracks: [
          _cached(id: 'c_old_play', canonicalId: 'cid_p', lastPlayedAtMs: 100),
          _cached(id: 'c_new', canonicalId: 'cid_p', lastPlayedAtMs: 999),
        ],
        isUnplayedCached: (_) => false,
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        playingCachedId: 'c_old_play',
        activeIsPlaying: true,
      );
      expect(favWithTwoCached, hasLength(1));
      expect(favWithTwoCached.single.favoriteId, 'f_p');
      expect(favWithTwoCached.single.cachedTrackId, 'c_old_play');
      expect(favWithTwoCached.single.isCurrent, isTrue);

      // Reverse-order alias merge: playing cached replaces cachedTrackId before an
      // empty-canonicalId favorite referencing the older cached ID is reconciled.
      final revOrder = buildStationPlaylist(
        stationId: 'lofi_piano',
        favorites: [
          _fav(id: 'c_old_alias', canonicalId: '', title: 'Legacy Fav', lastPlayedAtMs: 50),
          _fav(id: 'f_main', canonicalId: 'cid_rev', title: 'Main Fav', lastPlayedAtMs: 300),
        ],
        recentTracks: [
          _cached(id: 'c_playing', canonicalId: 'cid_rev', title: 'Playing Copy', lastPlayedAtMs: 200),
          _cached(id: 'c_old_alias', canonicalId: 'cid_rev', title: 'Old Alias Copy', lastPlayedAtMs: 100),
        ],
        isUnplayedCached: (_) => false,
        hasActiveTrack: true,
        activeStationId: 'lofi_piano',
        playingCachedId: 'c_playing',
        activeIsPlaying: true,
      );
      expect(revOrder, hasLength(1));
      expect(revOrder.single.favoriteId, 'f_main');
      expect(revOrder.single.cachedTrackId, 'c_playing');
      expect(revOrder.single.isCurrent, isTrue);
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

    test('auto-promoted cached track toggles pause/resume instead of restarting', () async {
      final fake = _PlaylistBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cached(id: 'c_seed', canonicalId: 'cid_seed', lastPlayedAtMs: 100),
            _cached(id: 'c_auto', canonicalId: 'cid_auto', lastPlayedAtMs: 200),
          ],
        );
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Simulate seamless auto-promotion into c_auto (playingCachedId is null;
      // activeTrackSource == 'cached' and segmentId == 'c_auto').
      await ctrl.playCachedTrack('c_seed', resumeRadioAfter: true);
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'c_auto',
          activeTrackSource: 'cached',
          positionMs: 1000,
          durationMs: 29440,
          eventSeq: 10,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      final callsBefore = fake.cachedCalls.length;
      final autoEntry = ctrl.stationPlaylistEntries('lofi_piano').first;
      expect(autoEntry.cachedTrackId, 'c_auto');
      expect(autoEntry.isCurrent, isTrue);
      expect(autoEntry.isPlaying, isTrue);

      expect(await ctrl.playOrToggleCachedTrack('c_auto'), isTrue);
      expect(fake.musicPauseCount, 1);
      expect(fake.cachedCalls.length, callsBefore);

      // Simulate native paused event, then resume via playOrToggleStationEntry.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'c_auto',
          activeTrackSource: 'cached',
          positionMs: 1000,
          durationMs: 29440,
          eventSeq: 11,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      final pausedEntry = ctrl.stationPlaylistEntries('lofi_piano').first;
      expect(await ctrl.playOrToggleStationEntry(pausedEntry), isTrue);
      expect(fake.musicResumeCount, 1);
      expect(fake.cachedCalls.length, callsBefore);
    });

    test('live track merged with newly saved favorite toggles pause/resume instead of restarting', () async {
      final fake = _PlaylistBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.selectStation('city_pop', startImmediately: true);
      final liveSeg = ctrl.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: liveSeg,
          presetId: 'city_pop',
          positionMs: 5000,
          durationMs: 29440,
          eventSeq: 20,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      final take = ctrl.activeTake!;
      expect(await ctrl.requestFavoriteTake(take.takeId), TakeFavoriteStatus.saved);

      final merged = ctrl.stationPlaylistEntries('city_pop').first;
      expect(merged.source, StationPlaylistEntrySource.favorite);
      expect(merged.favoriteId, isNotNull);
      expect(merged.canonicalId, take.canonicalId);

      final favPlaysBefore = fake.musicPlayedFavoriteIds.length;
      expect(await ctrl.playOrToggleStationEntry(merged), isTrue);
      expect(fake.musicPauseCount, 1);
      expect(fake.musicPlayedFavoriteIds.length, favPlaysBefore);
    });

    test('background-produced track stays hidden during history reload and after clearLocalStateOnly until played', () async {
      final fake = _PlaylistBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.selectStation('lofi_piano', startImmediately: true);
      final fgSeg = ctrl.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: fgSeg,
          presetId: 'lofi_piano',
          positionMs: 1000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 30,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      expect(fake.bgJobs, isNotEmpty);
      final bgJob = fake.bgJobs.last;

      // Put bgJob.segId into session history and verify it NEVER appears during ANY reload notification.
      final reloadGate = Completer<MusicSessionHistory>();
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cached(id: bgJob.segId, station: 'lofi_piano', canonicalId: 'cid_bg', lastPlayedAtMs: 500)],
      );
      fake.musicGetSessionHistoryOverride = () => reloadGate.future;
      var leakedDuringReload = false;
      void watchLeak() {
        if (ctrl.stationPlaylistEntries('lofi_piano').any((e) => e.cachedTrackId == bgJob.segId)) {
          leakedDuringReload = true;
        }
      }
      ctrl.addListener(watchLeak);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: bgJob.segId,
          presetId: 'lofi_piano',
          productionJobEvent: true,
          productionJobId: bgJob.jobId,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: bgJob.epoch,
          eventSeq: 31,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      expect(leakedDuringReload, isFalse);
      reloadGate.complete(fake.musicSessionHistory);
      fake.musicGetSessionHistoryOverride = null;
      await Future<void>.delayed(Duration.zero);
      ctrl.removeListener(watchLeak);
      expect(leakedDuringReload, isFalse);
      expect(
        ctrl.stationPlaylistEntries('lofi_piano').any((e) => e.cachedTrackId == bgJob.segId),
        isFalse,
      );

      // Switching stations triggers cancel() -> clearLocalStateOnly(); unplayed bg track stays hidden.
      await ctrl.selectStation('city_pop', startImmediately: false);
      expect(
        ctrl.stationPlaylistEntries('lofi_piano').any((e) => e.cachedTrackId == bgJob.segId),
        isFalse,
      );

      // Playing the track consumes the unplayed marker so it becomes visible.
      expect(await ctrl.playCachedTrack(bgJob.segId), isTrue);
      expect(
        ctrl.stationPlaylistEntries('lofi_piano').any((e) => e.cachedTrackId == bgJob.segId),
        isTrue,
      );
    });

    test('stale favorite or cached entries fail fast without starting NPU generation', () async {
      final fake = _PlaylistBridge()
        ..musicFavorites = [
          _fav(id: 'f_deleted', station: 'lofi_piano', canonicalId: 'cid_d', lastPlayedAtMs: 100),
          _fav(id: 'f_disk_gone', station: 'lofi_piano', canonicalId: 'cid_g', lastPlayedAtMs: 200),
        ]
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cached(id: 'c_fallback', station: 'lofi_piano', canonicalId: 'cid_d', lastPlayedAtMs: 100),
          ],
        );
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Missing cached id fails fast without calling bridge or starting NPU.
      final startsBefore = fake.musicStartCalls.length;
      expect(await ctrl.playOrToggleCachedTrack('c_missing'), isFalse);
      expect(fake.cachedCalls, isEmpty);
      expect(fake.musicStartCalls.length, startsBefore);

      // Disk open failure for existing cached track does NOT fall back to fresh NPU.
      fake.failNextCachedOpen = true;
      expect(await ctrl.playOrToggleCachedTrack('c_fallback'), isFalse);
      expect(fake.musicStartCalls.length, startsBefore);

      // Capture merged entry (f_deleted + c_fallback), then delete f_deleted from live list.
      final mergedEntry = ctrl.stationPlaylistEntries('lofi_piano').firstWhere((e) => e.favoriteId == 'f_deleted');
      fake.musicFavorites = fake.musicFavorites.where((f) => f.id != 'f_deleted').toList();
      await ctrl.deleteFavorite('f_deleted');
      expect(await ctrl.playOrToggleStationEntry(mergedEntry), isTrue);
      expect(fake.cachedCalls.last.id, 'c_fallback');
      expect(fake.musicStartCalls.length, startsBefore);

      // Favorite deleted AND no cached copy -> fail fast (false, 0 NPU starts).
      final orphanEntry = StationPlaylistEntry(
        key: 'orphan',
        canonicalId: 'cid_orphan',
        source: StationPlaylistEntrySource.favorite,
        stationId: 'lofi_piano',
        title: 'Orphan',
        durationMs: 29440,
        isVocal: false,
        favoriteId: 'f_gone_forever',
      );
      expect(await ctrl.playOrToggleStationEntry(orphanEntry), isFalse);
      expect(fake.musicStartCalls.length, startsBefore);

      // Existing favorite whose native open fails must NOT fall back to fresh NPU.
      final diskGoneEntry = ctrl.stationPlaylistEntries('lofi_piano').firstWhere((e) => e.favoriteId == 'f_disk_gone');
      fake.musicPlayFavoriteResult = (ok: false, code: 'NOT_FOUND');
      expect(await ctrl.playOrToggleStationEntry(diskGoneEntry), isFalse);
      expect(fake.musicStartCalls.length, startsBefore);
    });

    test('deleting cross-station favorite started with resumeRadioAfter stops playback cleanly', () async {
      final fake = _PlaylistBridge()
        ..musicFavorites = [
          _fav(id: 'f_city', station: 'city_pop', canonicalId: 'cid_city', lastPlayedAtMs: 20),
        ];
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final cityEntry = ctrl.stationPlaylistEntries('city_pop').single;
      expect(await ctrl.playOrToggleStationEntry(cityEntry), isTrue);
      expect(fake.musicPlayedFavoriteDetails.last.continuousRadio, isTrue);
      expect(ctrl.stationPlaylistEntries('city_pop').single.isCurrent, isTrue);
      expect(ctrl.stationPlaylistEntries('lofi_piano'), isEmpty);

      final stopsBefore = fake.musicStopCount;
      expect(await ctrl.deleteFavorite('f_city'), isTrue);
      expect(fake.musicStopCount, stopsBefore + 1);
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.stationPlaylistEntries('city_pop'), isEmpty);
      expect(ctrl.stationPlaylistEntries('lofi_piano'), isEmpty);
    });

    test('promoting active cached track when native removes cache keeps station attribution and toggles pause', () async {
      final fake = _PlaylistBridge()
        ..removeCachedOnPromote = true
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cached(
              id: 'c_city_live',
              station: 'city_pop',
              canonicalId: 'cid_city_live',
              title: 'Neon Drive',
              lastPlayedAtMs: 500,
            ),
          ],
        );
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Current station is lofi_piano, play a cached track from city_pop.
      final entry = ctrl.stationPlaylistEntries('city_pop').single;
      expect(await ctrl.playOrToggleStationEntry(entry), isTrue);
      expect(ctrl.stationPlaylistEntries('city_pop').single.isCurrent, isTrue);
      expect(ctrl.stationPlaylistEntries('lofi_piano'), isEmpty);

      // Promote while playing: native removes c_city_live from session history.
      expect(await ctrl.toggleStationEntryFavorite(entry), isTrue);
      expect(ctrl.recentTracks, isEmpty);

      // Promoted favorite stays pinned on city_pop and NEVER leaks onto lofi_piano.
      final cityList = ctrl.stationPlaylistEntries('city_pop');
      expect(cityList, hasLength(1));
      expect(cityList.single.favoriteId, 'fav_promoted_c_city_live');
      expect(cityList.single.isCurrent, isTrue);
      expect(cityList.single.isPlaying, isTrue);
      expect(ctrl.stationPlaylistEntries('lofi_piano'), isEmpty);

      // Tapping promoted entry toggles pause instead of restarting favorite playback.
      final favPlaysBefore = fake.musicPlayedFavoriteIds.length;
      expect(await ctrl.playOrToggleStationEntry(cityList.single), isTrue);
      expect(fake.musicPauseCount, 1);
      expect(fake.musicPlayedFavoriteIds.length, favPlaysBefore);

      // Unfavoriting while still playing stops cleanly with zero cross-station leak.
      final stopsBefore = fake.musicStopCount;
      expect(await ctrl.toggleStationEntryFavorite(cityList.single), isTrue);
      expect(fake.musicStopCount, stopsBefore + 1);
      expect(ctrl.stationPlaylistEntries('city_pop'), isEmpty);
      expect(ctrl.stationPlaylistEntries('lofi_piano'), isEmpty);
    });

    test('failed open of unplayed cached track leaves it hidden in error state and whitespace fallbackTitle falls back cleanly', () async {
      final fake = _PlaylistBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.selectStation('lofi_piano', startImmediately: true);
      final fgSeg = ctrl.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: fgSeg,
          presetId: 'lofi_piano',
          positionMs: 1000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 80,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      final bgJob = fake.bgJobs.last;

      // Mark bgJob as produced/unplayed, then fail when opening it directly.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cached(
            id: bgJob.segId,
            station: 'lofi_piano',
            canonicalId: 'cid_bg_err',
            title: 'Hidden Unplayed',
            lastPlayedAtMs: 900,
          ),
        ],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: bgJob.segId,
          presetId: 'lofi_piano',
          productionJobEvent: true,
          productionJobId: bgJob.jobId,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: bgJob.epoch,
          eventSeq: 81,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      fake.failNextCachedOpen = true;
      expect(
        await ctrl.playCachedTrack(bgJob.segId, resumeRadioAfter: false, fallbackToFreshOnFailure: false),
        isFalse,
      );
      expect(ctrl.state, MusicPlaybackState.error);
      expect(
        ctrl.stationPlaylistEntries('lofi_piano').any((e) => e.cachedTrackId == bgJob.segId),
        isFalse,
      );

      // Whitespace fallbackTitle falls back to entry.title -> _tune.presetId for untaked live clips.
      final reattachBridge = _PlaylistBridge()
        ..musicState = const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_untaked',
          presetId: 'lofi_piano',
          durationMs: 29440,
          positionMs: 2000,
        );
      final reattachCtrl = MusicRadioController(bridge: reattachBridge);
      addTearDown(reattachCtrl.dispose);
      await reattachCtrl.activate();
      expect(reattachCtrl.activeTake, isNull);
      final untaked = StationPlaylistEntry(
        key: 'live_u',
        canonicalId: '',
        source: StationPlaylistEntrySource.live,
        stationId: 'lofi_piano',
        title: 'Entry Title',
        durationMs: 29440,
        isVocal: false,
        isCurrent: true,
        isPlaying: true,
        liveSegmentId: 'seg_untaked',
      );
      expect(
        await reattachCtrl.toggleStationEntryFavorite(untaked, fallbackTitle: '   '),
        isTrue,
      );
      expect(reattachBridge.saveCalls.last.title, 'Entry Title');

      // Blank fallbackTitle + blank entry.title -> falls back to _tune.presetId.
      final blankTitleEntry = StationPlaylistEntry(
        key: 'live_u2',
        canonicalId: '',
        source: StationPlaylistEntrySource.live,
        stationId: 'lofi_piano',
        title: '   ',
        durationMs: 29440,
        isVocal: false,
        isCurrent: true,
        isPlaying: true,
        liveSegmentId: 'seg_untaked',
      );
      reattachBridge.musicFavorites = const [];
      await reattachCtrl.loadFavorites();
      expect(
        await reattachCtrl.toggleStationEntryFavorite(blankTitleEntry, fallbackTitle: '  '),
        isTrue,
      );
      expect(reattachBridge.saveCalls.last.title, 'lofi_piano');
    });
  });
}
