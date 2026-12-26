/// Pure synchronous station playlist builder merging favorites, cached tracks,
/// and the active live segment into a single deterministically ordered list.
library;

import 'package:flutter/foundation.dart';

import 'music_radio_models.dart';
import 'music_take_registry.dart';

enum StationPlaylistEntrySource { live, cached, favorite }

@immutable
class StationPlaylistEntry {
  const StationPlaylistEntry({
    required this.key, required this.canonicalId, required this.source,
    required this.stationId, required this.title, required this.durationMs,
    this.bpm, this.lyricId, required this.isVocal,
    this.isCurrent = false, this.isPlaying = false, this.isGenerating = false,
    this.isFavorited = false, this.favoriteStatus = TakeFavoriteStatus.notFavorited,
    this.lastPlayedAtMs = 0, this.cachedTrackId, this.favoriteId,
    this.liveSegmentId, this.favorite, this.cachedTrack,
  });

  final String key, canonicalId, stationId, title;
  final StationPlaylistEntrySource source;
  final int durationMs, lastPlayedAtMs;
  final int? bpm;
  final String? lyricId, cachedTrackId, favoriteId, liveSegmentId;
  final bool isVocal, isCurrent, isPlaying, isGenerating, isFavorited;
  final TakeFavoriteStatus favoriteStatus;
  final MusicFavorite? favorite;
  final MusicCachedTrack? cachedTrack;

  String get formattedDuration => formatRadioTimecode(durationMs);

  StationPlaylistEntry _asCurrent(bool playing, bool generating, TakeFavoriteStatus? override) {
    final st = favoriteId != null ? TakeFavoriteStatus.saved : (override ?? favoriteStatus);
    return StationPlaylistEntry(
      key: key, canonicalId: canonicalId, source: source, stationId: stationId,
      title: title, durationMs: durationMs, bpm: bpm, lyricId: lyricId,
      isVocal: isVocal, isCurrent: true, isPlaying: playing, isGenerating: generating,
      isFavorited: favoriteId != null || st == TakeFavoriteStatus.saved,
      favoriteStatus: st, lastPlayedAtMs: lastPlayedAtMs,
      cachedTrackId: cachedTrackId, favoriteId: favoriteId,
      liveSegmentId: liveSegmentId, favorite: favorite, cachedTrack: cachedTrack,
    );
  }
}

typedef _Row = ({StationPlaylistEntry entry, int createdAtMs, Set<String> aliasIds});

int _maxTs(Iterable<int> xs) => xs.fold(0, (a, b) => a >= b ? a : b);

bool _matches(_Row a, _Row b) =>
    (a.entry.canonicalId.isNotEmpty && a.entry.canonicalId == b.entry.canonicalId) ||
    a.aliasIds.any(b.aliasIds.contains);

int _favTs(MusicFavorite f) => _maxTs([f.stats.lastPlayedAtMs, f.createdAtMs]);

_Row _mergeRows(_Row x, _Row y, String? playingFavId, String? playingCachedId) {
  final a = x.entry, b = y.entry;
  final isFav = a.favorite != null || b.favorite != null;
  final fKeepA = playingFavId != null && a.favoriteId == playingFavId;
  final fKeepB = playingFavId != null && b.favoriteId == playingFavId;
  final p = isFav
      ? ((fKeepA || (a.favorite != null && !fKeepB && (b.favorite == null || _favTs(a.favorite!) >= _favTs(b.favorite!)))) ? a : b)
      : (b.lastPlayedAtMs > a.lastPlayedAtMs ? b : a);
  final o = identical(p, a) ? b : a;
  final cSrc = (playingCachedId != null && a.cachedTrackId == playingCachedId) ? a
      : (playingCachedId != null && b.cachedTrackId == playingCachedId) ? b
      : (b.cachedTrackId != null && (a.cachedTrackId == null || b.lastPlayedAtMs > a.lastPlayedAtMs || a.favorite != null) ? b : a);
  final cid = p.canonicalId.isNotEmpty ? p.canonicalId : o.canonicalId;
  return (
    entry: StationPlaylistEntry(
      key: cid.isNotEmpty ? cid : (isFav ? p.favoriteId! : (cSrc.cachedTrackId ?? p.key)),
      canonicalId: cid, stationId: p.stationId,
      source: isFav ? StationPlaylistEntrySource.favorite : StationPlaylistEntrySource.cached,
      title: p.title.isNotEmpty ? p.title : o.title,
      durationMs: p.durationMs > 0 ? p.durationMs : o.durationMs,
      bpm: p.bpm ?? o.bpm, lyricId: p.lyricId ?? o.lyricId,
      isVocal: isFav ? (p.favorite!.isVocal ?? o.isVocal) : p.isVocal,
      isFavorited: isFav, favoriteStatus: isFav ? TakeFavoriteStatus.saved : TakeFavoriteStatus.notFavorited,
      lastPlayedAtMs: _maxTs([a.lastPlayedAtMs, b.lastPlayedAtMs]),
      cachedTrackId: cSrc.cachedTrackId, cachedTrack: cSrc.cachedTrack,
      favoriteId: isFav ? p.favoriteId : null, favorite: isFav ? p.favorite : null,
    ),
    createdAtMs: _maxTs([x.createdAtMs, y.createdAtMs]),
    aliasIds: {...x.aliasIds, ...y.aliasIds},
  );
}

void _mergeInto(List<_Row> rows, _Row inc, String? playingFavId, String? playingCachedId) {
  var acc = inc;
  for (var changed = true; changed;) {
    changed = false;
    for (var i = rows.length - 1; i >= 0; i--) {
      if (!_matches(rows[i], acc)) continue;
      acc = _mergeRows(rows.removeAt(i), acc, playingFavId, playingCachedId);
      changed = true;
    }
  }
  rows.add(acc);
}

int _findCurrent(List<_Row> rows, String? favId, String? cachedId, String segId, String? cid) {
  if (favId != null && favId.isNotEmpty) {
    final i = rows.indexWhere((r) => r.entry.favoriteId == favId);
    if (i >= 0) return i;
  }
  if (cachedId != null && cachedId.isNotEmpty) {
    final i = rows.indexWhere((r) => r.entry.cachedTrackId == cachedId);
    if (i >= 0) return i;
  }
  if (segId.isNotEmpty) {
    final i = rows.indexWhere((r) => r.entry.cachedTrackId == segId || r.entry.favoriteId == segId);
    if (i >= 0) return i;
  }
  return (cid != null && cid.isNotEmpty) ? rows.indexWhere((r) => r.entry.canonicalId == cid) : -1;
}

/// Merges [favorites] and [recentTracks] for [stationId], hiding unplayed fresh
/// cached tracks unless playing, and pinning the active track at index 0.
List<StationPlaylistEntry> buildStationPlaylist({
  required String stationId,
  required List<MusicFavorite> favorites,
  required List<MusicCachedTrack> recentTracks,
  required bool Function(String id) isUnplayedCached,
  bool hasActiveTrack = false, String? activeStationId, bool isBenchmarkActive = false,
  String? playingFavoriteId, String? playingCachedId, String activeSegmentId = '',
  String? activeCanonicalId, String? activeTitle, int activeDurationMs = 0,
  int? activeBpm, String? activeLyricId, bool activeIsVocal = false,
  bool activeIsPlaying = false, bool activeIsGenerating = false,
  TakeFavoriteStatus? activeFavoriteStatus,
}) {
  final rows = <_Row>[];
  for (final f in favorites) {
    if (f.presetId != stationId) continue;
    _mergeInto(rows, (entry: _fromFav(f, _favTs(f)), createdAtMs: f.createdAtMs, aliasIds: {if (f.id.isNotEmpty) f.id}), playingFavoriteId, playingCachedId);
  }
  for (final c in recentTracks) {
    if (c.presetId != stationId || (isUnplayedCached(c.id) && c.id != playingCachedId)) continue;
    final ts = _maxTs([c.stats.lastPlayedAtMs, c.lastAccessedAtMs, c.createdAtMs]);
    _mergeInto(rows, (entry: _fromCached(c, ts), createdAtMs: c.createdAtMs, aliasIds: {if (c.id.isNotEmpty) c.id}), playingFavoriteId, playingCachedId);
  }
  StationPlaylistEntry? current;
  if (hasActiveTrack && activeStationId == stationId && !isBenchmarkActive) {
    final i = _findCurrent(rows, playingFavoriteId, playingCachedId, activeSegmentId, activeCanonicalId);
    if (i >= 0) {
      current = rows.removeAt(i).entry._asCurrent(activeIsPlaying, activeIsGenerating, activeFavoriteStatus);
    } else {
      final st = activeFavoriteStatus ?? TakeFavoriteStatus.notFavorited;
      current = StationPlaylistEntry(
        key: activeSegmentId.isNotEmpty ? 'live_$activeSegmentId' : 'live_current',
        canonicalId: activeCanonicalId ?? '', source: StationPlaylistEntrySource.live,
        stationId: stationId, title: sanitizeFavoriteTitle(activeTitle ?? ''),
        durationMs: activeDurationMs, bpm: activeBpm, lyricId: activeLyricId,
        isVocal: activeIsVocal, isCurrent: true, isPlaying: activeIsPlaying,
        isGenerating: activeIsGenerating, isFavorited: st == TakeFavoriteStatus.saved,
        favoriteStatus: st, liveSegmentId: activeSegmentId,
      );
    }
  }
  rows.sort((a, b) {
    final p = b.entry.lastPlayedAtMs.compareTo(a.entry.lastPlayedAtMs);
    if (p != 0) return p;
    final cr = b.createdAtMs.compareTo(a.createdAtMs);
    return cr != 0 ? cr : a.entry.key.compareTo(b.entry.key);
  });
  return [?current, for (final r in rows) r.entry];
}

StationPlaylistEntry _fromFav(MusicFavorite f, int ts) => StationPlaylistEntry(
  key: f.canonicalId.isNotEmpty ? f.canonicalId : f.id, canonicalId: f.canonicalId,
  source: StationPlaylistEntrySource.favorite, stationId: f.presetId,
  title: sanitizeFavoriteTitle(f.title), durationMs: f.durationMs,
  bpm: f.bpm, lyricId: f.lyricId, isVocal: f.isVocal ?? (f.lyricId?.isNotEmpty ?? false),
  isFavorited: true, favoriteStatus: TakeFavoriteStatus.saved,
  lastPlayedAtMs: ts, favoriteId: f.id, favorite: f,
);

StationPlaylistEntry _fromCached(MusicCachedTrack c, int ts) => StationPlaylistEntry(
  key: c.canonicalId.isNotEmpty ? c.canonicalId : c.id, canonicalId: c.canonicalId,
  source: StationPlaylistEntrySource.cached, stationId: c.presetId,
  title: sanitizeFavoriteTitle(c.title), durationMs: c.durationMs,
  bpm: c.bpm, lyricId: c.lyricId, isVocal: c.isVocal,
  lastPlayedAtMs: ts, cachedTrackId: c.id, cachedTrack: c,
);
