/// Pure-Dart in-memory take registry with monotonic per-`(lyricId, lyricRevision)`
/// numbering, A/B traversal, and synchronous O(1) favorite status reads.
library;

import 'endless_radio_scheduler.dart';
import 'music_radio_models.dart';

enum TakeFavoriteStatus { notFavorited, pendingEof, saving, saved, failed }

class MusicTakeRecord {
  const MusicTakeRecord({
    required this.takeId,
    required this.segmentId,
    required this.takeIndex,
    required this.stationId,
    required this.stationRevision,
    required this.seed,
    this.lyricId,
    this.lyricRevision,
    this.lyricsSnapshot = '',
    required this.title,
    required this.bpm,
    required this.caption,
    required this.durationMs,
    required this.canonicalId,
    this.favoriteId,
    this.cachedTrackId,
    required this.createdAtMs,
  });

  final String takeId, segmentId, stationId, lyricsSnapshot, title, caption, canonicalId;
  final String? lyricId, favoriteId, cachedTrackId;
  final int takeIndex, stationRevision, seed, bpm, durationMs, createdAtMs;
  final int? lyricRevision;

  bool get isPlayable =>
      (cachedTrackId?.isNotEmpty ?? false) || (favoriteId?.isNotEmpty ?? false);

  MusicTakeRecord copyWith({
    String? segmentId,
    String? title,
    int? durationMs,
    String? favoriteId,
    bool clearFavoriteId = false,
    String? cachedTrackId,
    bool clearCachedTrackId = false,
  }) => MusicTakeRecord(
    takeId: takeId, segmentId: segmentId ?? this.segmentId, takeIndex: takeIndex,
    stationId: stationId, stationRevision: stationRevision, seed: seed,
    lyricId: lyricId, lyricRevision: lyricRevision, lyricsSnapshot: lyricsSnapshot,
    title: title ?? this.title, bpm: bpm, caption: caption,
    durationMs: durationMs ?? this.durationMs, canonicalId: canonicalId,
    favoriteId: clearFavoriteId ? null : (favoriteId ?? this.favoriteId),
    cachedTrackId: clearCachedTrackId ? null : (cachedTrackId ?? this.cachedTrackId),
    createdAtMs: createdAtMs,
  );
}

class MusicTakeRegistry {
  MusicTakeRegistry({this.maxTakes = 64});

  final int maxTakes;
  final Map<String, MusicTakeRecord> _takes = <String, MusicTakeRecord>{};
  final Map<String, int> _nextTakeIndexByKey = <String, int>{};
  Map<String, TakeFavoriteStatus> _statuses = const <String, TakeFavoriteStatus>{};

  static String _groupKey(String lyricId, int? rev) => '$lyricId:${rev ?? 1}';

  Map<String, TakeFavoriteStatus> get favoriteStatuses => _statuses;
  TakeFavoriteStatus favoriteStatusFor(String takeId) =>
      _statuses[takeId] ?? TakeFavoriteStatus.notFavorited;
  MusicTakeRecord? takeById(String takeId) => _takes[takeId];
  MusicTakeRecord? takeBySegmentId(String segmentId) => segmentId.isEmpty
      ? null
      : (_takes[segmentId] ??
            _takes.values.where((t) => t.segmentId == segmentId).firstOrNull);
  MusicTakeRecord? takeByFavoriteId(String favoriteId) => favoriteId.isEmpty
      ? null
      : _takes.values.where((t) => t.favoriteId == favoriteId).firstOrNull;
  MusicTakeRecord? _findByCanonical(String canonicalId) => canonicalId.isEmpty
      ? null
      : _takes.values.where((t) => t.canonicalId == canonicalId).firstOrNull;

  void _setStatus(String takeId, TakeFavoriteStatus status) {
    if (_statuses[takeId] == status) return;
    final next = Map<String, TakeFavoriteStatus>.of(_statuses);
    status == TakeFavoriteStatus.notFavorited ? next.remove(takeId) : next[takeId] = status;
    _statuses = Map<String, TakeFavoriteStatus>.unmodifiable(next);
  }

  void _evictIfNeeded() {
    if (_takes.length <= maxTakes) return;
    final victimIds = _takes.keys.take(_takes.length - maxTakes).toList();
    final nextStatuses = Map<String, TakeFavoriteStatus>.of(_statuses);
    var changed = false;
    for (final id in victimIds) {
      _takes.remove(id);
      changed = nextStatuses.remove(id) != null || changed;
    }
    if (changed) _statuses = Map<String, TakeFavoriteStatus>.unmodifiable(nextStatuses);
  }

  MusicTakeRecord recordTake({
    required String takeId,
    String? segmentId,
    required String stationId,
    required int stationRevision,
    required int seed,
    String? lyricId,
    int? lyricRevision,
    String lyricsSnapshot = '',
    required String title,
    required int bpm,
    required String caption,
    required int durationMs,
    String? canonicalId,
    String? favoriteId,
    String? cachedTrackId,
    required int createdAtMs,
  }) {
    final existing = _takes[takeId];
    if (existing != null) {
      return _takes[takeId] = existing.copyWith(
        title: title.isNotEmpty ? title : existing.title,
        durationMs: durationMs > 0 ? durationMs : existing.durationMs,
        favoriteId: favoriteId ?? existing.favoriteId,
        cachedTrackId: cachedTrackId ?? existing.cachedTrackId,
      );
    }
    final cleanLyricId = (lyricId?.trim().isNotEmpty == true) ? lyricId!.trim() : null;
    final cleanRev = cleanLyricId == null ? null : ((lyricRevision ?? 1) < 1 ? 1 : (lyricRevision ?? 1));
    var takeIndex = 1;
    if (cleanLyricId != null) {
      final key = _groupKey(cleanLyricId, cleanRev);
      takeIndex = _nextTakeIndexByKey[key] ?? 1;
      _nextTakeIndexByKey[key] = takeIndex + 1;
    }
    final record = MusicTakeRecord(
      takeId: takeId,
      segmentId: (segmentId != null && segmentId.isNotEmpty) ? segmentId : takeId,
      takeIndex: takeIndex,
      stationId: stationId,
      stationRevision: stationRevision < 1 ? 1 : stationRevision,
      seed: seed,
      lyricId: cleanLyricId,
      lyricRevision: cleanRev,
      lyricsSnapshot: lyricsSnapshot,
      title: title,
      bpm: bpm,
      caption: caption,
      durationMs: durationMs < 0 ? 0 : durationMs,
      canonicalId: (canonicalId != null && canonicalId.isNotEmpty)
          ? canonicalId
          : computeCanonicalTrackId(presetId: stationId, seed: seed, lyricId: cleanLyricId),
      favoriteId: (favoriteId != null && favoriteId.isNotEmpty) ? favoriteId : null,
      cachedTrackId: (cachedTrackId != null && cachedTrackId.isNotEmpty) ? cachedTrackId : null,
      createdAtMs: createdAtMs,
    );
    _takes[takeId] = record;
    _evictIfNeeded();
    return record;
  }

  List<MusicTakeRecord> takesForLyric(String lyricId, {int? revision}) =>
      List<MusicTakeRecord>.unmodifiable(
        _takes.values
            .where((t) => t.lyricId == lyricId && (revision == null || t.lyricRevision == revision))
            .toList()
          ..sort((a, b) => a.takeIndex.compareTo(b.takeIndex)),
      );

  MusicTakeRecord? _neighborTake(String currentTakeId, int delta) {
    final cur = _takes[currentTakeId];
    if (cur == null || cur.lyricId == null) return null;
    final group = takesForLyric(cur.lyricId!, revision: cur.lyricRevision);
    final idx = group.indexWhere((t) => t.takeId == currentTakeId);
    if (idx < 0) return null;
    for (var i = idx + delta; i >= 0 && i < group.length; i += delta) {
      if (group[i].isPlayable) return group[i];
    }
    return null;
  }

  MusicTakeRecord? previousTake(String currentTakeId) => _neighborTake(currentTakeId, -1);
  MusicTakeRecord? nextTake(String currentTakeId) => _neighborTake(currentTakeId, 1);

  void removeUnplayedTake(String takeId) {
    final take = _takes.remove(takeId);
    if (take == null) return;
    if (_statuses.containsKey(takeId)) {
      _statuses = Map<String, TakeFavoriteStatus>.unmodifiable(
        Map<String, TakeFavoriteStatus>.of(_statuses)..remove(takeId),
      );
    }
    if (take.lyricId != null) {
      final key = _groupKey(take.lyricId!, take.lyricRevision);
      final nextIdx = _nextTakeIndexByKey[key];
      if (nextIdx != null && take.takeIndex == nextIdx - 1) {
        _nextTakeIndexByKey[key] = nextIdx - 1;
      }
    }
  }

  void setFavoriteStatus(String takeId, TakeFavoriteStatus status, {String? favoriteId}) {
    final cur = _takes[takeId];
    if (cur != null) {
      if (status == TakeFavoriteStatus.notFavorited) {
        _takes[takeId] = cur.copyWith(clearFavoriteId: true);
      } else if (favoriteId != null && favoriteId.isNotEmpty) {
        _takes[takeId] = cur.copyWith(favoriteId: favoriteId);
      }
    }
    _setStatus(takeId, status);
  }

  void markFavoriteDeleted(String favoriteId) {
    if (favoriteId.isEmpty) return;
    final nextStatuses = Map<String, TakeFavoriteStatus>.of(_statuses);
    var changed = false;
    for (final entry in _takes.entries.toList()) {
      final take = entry.value;
      if (take.favoriteId == favoriteId || take.takeId == favoriteId) {
        _takes[entry.key] = take.copyWith(clearFavoriteId: true);
        changed = nextStatuses.remove(entry.key) != null || changed;
      }
    }
    if (changed) _statuses = Map<String, TakeFavoriteStatus>.unmodifiable(nextStatuses);
  }

  void hydrateFromCatalog(List<MusicFavorite> favorites, List<MusicCachedTrack> recentTracks) {
    final cachedIds = <String>{for (final t in recentTracks) if (t.id.isNotEmpty) t.id};
    for (final entry in _takes.entries.toList()) {
      final cid = entry.value.cachedTrackId;
      if (cid != null && !cachedIds.contains(cid)) {
        _takes[entry.key] = entry.value.copyWith(clearCachedTrackId: true);
      }
    }
    for (final fav in favorites) {
      final match = _takes[fav.id] ??
          takeByFavoriteId(fav.id) ??
          _findByCanonical(fav.canonicalId);
      if (match != null) {
        _takes[match.takeId] = match.copyWith(
          favoriteId: fav.id,
          durationMs: fav.durationMs > 0 ? fav.durationMs : match.durationMs,
        );
        _setStatus(match.takeId, TakeFavoriteStatus.saved);
      } else {
        final seeded = recordTake(
          takeId: fav.id, segmentId: fav.id, stationId: fav.presetId,
          stationRevision: 1, seed: fav.seed, lyricId: fav.lyricId,
          lyricRevision: fav.lyricRevision ?? (fav.lyricId != null ? 1 : null), title: fav.title,
          bpm: fav.bpm ?? 90, caption: fav.caption, durationMs: fav.durationMs,
          canonicalId: fav.canonicalId, favoriteId: fav.id, createdAtMs: fav.createdAtMs,
        );
        _setStatus(seeded.takeId, TakeFavoriteStatus.saved);
      }
    }
    for (final t in recentTracks) {
      final match = _takes[t.id] ??
          takeBySegmentId(t.id) ??
          _findByCanonical(t.canonicalId);
      if (match != null) {
        _takes[match.takeId] = match.copyWith(
          segmentId: t.id.isNotEmpty ? t.id : match.segmentId,
          title: t.title.isNotEmpty ? t.title : match.title,
          durationMs: t.durationMs > 0 ? t.durationMs : match.durationMs,
          cachedTrackId: t.id.isNotEmpty ? t.id : match.cachedTrackId,
        );
        continue;
      }
      recordTake(
        takeId: t.id, segmentId: t.id, stationId: t.presetId, stationRevision: 1,
        seed: t.seed, lyricId: t.lyricId, lyricRevision: t.lyricRevision ?? (t.lyricId != null ? 1 : null),
        title: t.title, bpm: t.bpm ?? 90, caption: t.caption, durationMs: t.durationMs,
        canonicalId: t.canonicalId, cachedTrackId: t.id, createdAtMs: t.createdAtMs,
      );
    }
  }

  List<MusicTakeRecord> pendingForSegment(String segmentId) => segmentId.isEmpty
      ? const <MusicTakeRecord>[]
      : _takes.values
          .where((t) => t.segmentId == segmentId && favoriteStatusFor(t.takeId) == TakeFavoriteStatus.pendingEof)
          .toList();

  int failPendingForSegment(String segmentId) {
    final pending = pendingForSegment(segmentId);
    for (final take in pending) {
      _setStatus(take.takeId, TakeFavoriteStatus.failed);
    }
    return pending.length;
  }
}
