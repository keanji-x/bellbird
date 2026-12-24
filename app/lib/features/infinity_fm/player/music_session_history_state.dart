import 'music_radio_models.dart';

/// Pure-Dart state holder for the 5-track LRU session cache, single most
/// recently left track ID (matching baseline `76f151a` skip-previous
/// semantics), and idle cold-start resume candidate.
class MusicSessionHistoryState {
  MusicSessionHistory _history = const MusicSessionHistory();
  MusicCachedTrack? _resumeCandidate;
  int _resumePositionMs = 0;
  bool _resumeDismissedByUser = false;
  String? _previousTrackId;

  MusicSessionHistory get history => _history;
  List<MusicCachedTrack> get recentTracks => _history.tracks;
  MusicCachedTrack? get resumeCandidate => _resumeCandidate;
  int get resumePositionMs => _resumePositionMs;
  bool get resumeDismissedByUser => _resumeDismissedByUser;
  bool get hasPreviousTrack => _previousTrackId != null;
  String? get previousTrackId => _previousTrackId;

  void replaceHistory(MusicSessionHistory nextHistory) {
    _history = nextHistory;
  }

  MusicCachedTrack? findById(String id) =>
      _history.tracks.where((t) => t.id == id).firstOrNull;

  /// Records [leavingId] as the single most recently left track ID.
  /// Ignores blank IDs and self-transitions (`leavingId == nextId`).
  void recordPreviousTrack(String? leavingId, {String? nextId}) {
    final id = leavingId?.trim();
    if (id == null || id.isEmpty) return;
    if (nextId != null && nextId == id) return;
    _previousTrackId = id;
  }

  /// Clears and returns the recorded previous track ID, if any.
  String? popPreviousTrack() {
    final id = _previousTrackId;
    _previousTrackId = null;
    return id;
  }

  /// Resolves the best previous cached track relative to [currentTrackId]:
  /// 1. Prefers the single recorded [_previousTrackId] only if it differs from
  ///    [currentTrackId] and still exists in the 5-track LRU cache.
  /// 2. Otherwise walks the ring cache order without picking current.
  MusicCachedTrack? resolvePreviousTrack(String currentTrackId) {
    final tracks = _history.tracks;
    if (tracks.isEmpty) return null;

    final prevId = _previousTrackId;
    if (prevId != null && prevId.isNotEmpty && prevId != currentTrackId) {
      final matched = findById(prevId);
      if (matched != null) return matched;
    }

    final idx = tracks.indexWhere((t) => t.id == currentTrackId);
    if (idx >= 0) {
      for (int step = 1; step < tracks.length; step++) {
        final candidate = tracks[(idx + step) % tracks.length];
        if (candidate.id != currentTrackId) {
          return candidate;
        }
      }
      return null;
    }
    return tracks.where((t) => t.id != currentTrackId).firstOrNull;
  }

  /// Computes the idle cold-start resume candidate and clamped position, or
  /// `null` when dismissed, non-idle, actively playing, or missing.
  ({MusicCachedTrack track, int positionMs})? findResumeCandidate({
    required bool isIdle,
    required bool hasActivePlayback,
  }) {
    if (_resumeDismissedByUser || !isIdle || hasActivePlayback) {
      return null;
    }
    final last = _history.lastTrack;
    if (last == null) return null;
    final clamped = last.durationMs > 0
        ? _history.lastPositionMs.clamp(0, last.durationMs)
        : _history.lastPositionMs;
    return (track: last, positionMs: clamped);
  }

  /// Refreshes [resumeCandidate] / [resumePositionMs] when eligible while idle.
  /// Returns the applied candidate when populated, or `null` otherwise.
  ({MusicCachedTrack track, int positionMs})? applyResumeCandidateIfIdle({
    required bool isIdle,
    required bool hasActivePlayback,
  }) {
    if (_resumeDismissedByUser || !isIdle || hasActivePlayback) {
      return null;
    }
    final candidate = findResumeCandidate(
      isIdle: isIdle,
      hasActivePlayback: hasActivePlayback,
    );
    if (candidate == null) {
      _resumeCandidate = null;
      _resumePositionMs = 0;
      return null;
    }
    _resumeCandidate = candidate.track;
    _resumePositionMs = candidate.positionMs;
    return candidate;
  }

  /// Clears the cached resume candidate (optionally suppressing re-population
  /// until the next [resetResumeDismissal]).
  void clearResumeCandidate({bool dismiss = false}) {
    _resumeCandidate = null;
    _resumePositionMs = 0;
    if (dismiss) _resumeDismissedByUser = true;
  }

  void resetResumeDismissal() {
    _resumeDismissedByUser = false;
  }

  /// Updates the idle resume cursor after a seek.
  void updateResumePosition(int clampedPositionMs) {
    if (_resumeCandidate == null) return;
    _resumePositionMs = clampedPositionMs;
    _history = _history.copyWith(lastPositionMs: clampedPositionMs);
  }

  /// Moves [track] to the front of the in-memory LRU cache snapshot.
  void promoteTrackToFront(
    MusicCachedTrack track, {
    required int positionMs,
  }) {
    final reordered = [
      track,
      ..._history.tracks.where((t) => t.id != track.id),
    ];
    _history = MusicSessionHistory(
      lastTrackId: track.id,
      lastPositionMs: positionMs,
      tracks: reordered,
    );
  }

  /// Resets ephemeral dismissal and recorded previous track on deactivation.
  void resetForDeactivate() {
    _resumeDismissedByUser = false;
    _previousTrackId = null;
  }
}
