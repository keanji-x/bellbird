/// Pure-Dart rolling session counter, seed allocator, and per-segment
/// metadata snapshot state extracted from `MusicRadioController`.
library;

/// Immutable metadata snapshot captured when a segment is queued or started so
/// deleting a playing custom station or lyric draft never misattributes a
/// subsequently saved favorite clip.
class SegmentMetaSnapshot {
  const SegmentMetaSnapshot({
    required this.segmentId,
    required this.presetId,
    required this.stationName,
    required this.caption,
    required this.bpm,
    required this.lyricId,
    this.rollingSessionId,
  });

  factory SegmentMetaSnapshot.fromTune({
    required String segmentId,
    required String presetId,
    required String stationName,
    required String caption,
    required int bpm,
    required String effectiveLyrics,
    required String? activeLyricId,
    required String? rollingSessionId,
  }) => SegmentMetaSnapshot(
    segmentId: segmentId,
    presetId: presetId,
    stationName: stationName,
    caption: caption,
    bpm: bpm,
    lyricId: effectiveLyrics.trim().isNotEmpty ? activeLyricId : null,
    rollingSessionId: rollingSessionId,
  );

  final String segmentId;
  final String presetId;
  final String stationName;
  final String caption;
  final int bpm;
  final String? lyricId;
  final String? rollingSessionId;

  SegmentMetaSnapshot clearLyricId() => SegmentMetaSnapshot(
    segmentId: segmentId,
    presetId: presetId,
    stationName: stationName,
    caption: caption,
    bpm: bpm,
    lyricId: null,
    rollingSessionId: rollingSessionId,
  );
}

/// Manages Rolling Latent continuation session identity/counters, 32-bit seed
/// allocation (with pinned-seed deduplication), and active/prebuffered segment
/// metadata snapshots.
class MusicRollingState {
  MusicRollingState({int initialSeed = 1001}) : _nextSeed = initialSeed;

  static const int _maxPinnedSeeds = 64;

  String? _sessionId;
  int _seq = 0;
  int _accumulatedMs = 0;
  int _segmentCount = 0;
  int _currentSeed = 0;
  int _nextSeed;
  final List<int> _pinnedSeedsToSkip = <int>[];
  SegmentMetaSnapshot? _activeMeta;
  SegmentMetaSnapshot? _prebufferedMeta;

  String? get sessionId => _sessionId;
  int get accumulatedMs => _accumulatedMs;
  int get segmentCount => _segmentCount;
  int get currentSeed => _currentSeed;
  int get nextSeed => _nextSeed;
  SegmentMetaSnapshot? get activeMeta => _activeMeta;
  SegmentMetaSnapshot? get prebufferedMeta => _prebufferedMeta;

  void setCurrentSeed(int seed) {
    _currentSeed = seed;
  }

  void setNextSeed(int seed) {
    _nextSeed = seed;
  }

  void setActiveMeta(SegmentMetaSnapshot? meta) {
    _activeMeta = meta;
  }

  void setPrebufferedMeta(SegmentMetaSnapshot? meta) {
    _prebufferedMeta = meta;
  }

  void clearMeta() {
    _activeMeta = null;
    _prebufferedMeta = null;
  }

  /// Promotes [prebufferedMeta] to [activeMeta] when its ID matches [segmentId].
  void promotePrebufferedMeta(String? segmentId) {
    if (_prebufferedMeta != null && _prebufferedMeta!.segmentId == segmentId) {
      _activeMeta = _prebufferedMeta;
      _prebufferedMeta = null;
    }
  }

  /// Clears matching [lyricId] references from active and prebuffered metadata.
  void clearLyricId(String lyricId) {
    if (_activeMeta?.lyricId == lyricId) {
      _activeMeta = _activeMeta!.clearLyricId();
    }
    if (_prebufferedMeta?.lyricId == lyricId) {
      _prebufferedMeta = _prebufferedMeta!.clearLyricId();
    }
  }

  void resetCounters() {
    _accumulatedMs = 0;
    _segmentCount = 0;
  }

  void clearSession() {
    _sessionId = null;
    resetCounters();
  }

  void resetSession({required bool enabled}) {
    _sessionId = enabled ? 'roll_${++_seq}' : null;
    resetCounters();
  }

  void ensureSegmentCountAtLeastOne() {
    if (_segmentCount <= 0) _segmentCount = 1;
  }

  void accumulateSegment({
    required int lastObservedPosMs,
    required int durationMs,
  }) {
    final prevSegMs = lastObservedPosMs > 0 ? lastObservedPosMs : durationMs;
    if (prevSegMs > 0) {
      _accumulatedMs += prevSegMs;
    }
    _segmentCount = (_segmentCount <= 0 ? 1 : _segmentCount) + 1;
  }

  /// Prepares rolling session state before starting a new segment and returns
  /// the active rolling session ID plus whether it continues the prior session.
  ({String? activeSessionId, bool continueRolling}) prepareForNewSegment({
    required bool isProbe,
    required bool rollingEnabled,
    required bool requestedContinue,
    required bool isRollingRadioSession,
    required int lastObservedPosMs,
    required int durationMs,
  }) {
    final continuingSameSession =
        !isProbe &&
        requestedContinue &&
        rollingEnabled &&
        (_sessionId?.isNotEmpty ?? false);
    if (!continuingSameSession) {
      resetSession(enabled: rollingEnabled);
      if (!isProbe && rollingEnabled) ensureSegmentCountAtLeastOne();
    } else if (isRollingRadioSession) {
      accumulateSegment(
        lastObservedPosMs: lastObservedPosMs,
        durationMs: durationMs,
      );
    }
    final activeSid = (!isProbe && rollingEnabled) ? _sessionId : null;
    return (
      activeSessionId: activeSid,
      continueRolling: continuingSameSession && activeSid != null,
    );
  }

  /// Updates rolling counters on a segment boundary when native authoritative
  /// rolling metadata was not attached to the event.
  void reconcileLocalSegmentChange({
    required String? prevRollingSessionId,
    required bool isRollingRadioSession,
    required int lastObservedPosMs,
    required int durationMs,
  }) {
    final nextRollingSid = _activeMeta?.rollingSessionId;
    if (isRollingRadioSession &&
        prevRollingSessionId != null &&
        prevRollingSessionId.isNotEmpty &&
        prevRollingSessionId == nextRollingSid) {
      accumulateSegment(
        lastObservedPosMs: lastObservedPosMs,
        durationMs: durationMs,
      );
    } else if (!isRollingRadioSession ||
        prevRollingSessionId != nextRollingSid) {
      resetCounters();
      if (isRollingRadioSession &&
          nextRollingSid != null &&
          nextRollingSid.isNotEmpty) {
        ensureSegmentCountAtLeastOne();
      }
    }
  }

  /// Resolves immutable favorite metadata from [activeMeta] when it matches
  /// [segmentId], falling back to current tune defaults and stripping deleted
  /// lyric or station references.
  ({
    String title,
    String presetId,
    int bpm,
    String caption,
    String? lyricId,
  })
  resolveFavoriteMetadata({
    required String segmentId,
    required String fallbackTitle,
    required String fallbackPresetId,
    required int fallbackBpm,
    required String fallbackCaption,
    required String? fallbackLyricId,
    required bool Function(String lyricId) lyricExists,
    required bool Function(String presetId) stationExists,
  }) {
    final meta =
        (_activeMeta != null && _activeMeta!.segmentId == segmentId)
        ? _activeMeta
        : null;
    final rawLyricId = meta != null ? meta.lyricId : fallbackLyricId;
    final validLyricId =
        (rawLyricId != null && lyricExists(rawLyricId)) ? rawLyricId : null;
    final stationMissing = meta != null && !stationExists(meta.presetId);
    final resolvedTitle =
        (stationMissing && meta.stationName.isNotEmpty)
        ? meta.stationName
        : fallbackTitle;
    return (
      title: resolvedTitle,
      presetId: meta?.presetId ?? fallbackPresetId,
      bpm: meta?.bpm ?? fallbackBpm,
      caption: meta?.caption ?? fallbackCaption,
      lyricId: validLyricId,
    );
  }

  /// Applies authoritative native rolling session counters.
  ///
  /// Returns `true` when the caller should enable `rollingContinuation` on its
  /// tune config (preserving existing auto-sync behavior).
  bool applyAuthoritative({
    required String rollingSessionId,
    required int rollingAccumulatedMs,
    required int rollingSegmentIndex,
    required bool currentRollingEnabled,
    required bool requirePositiveProgressForEnable,
    required bool clearWhenEmpty,
  }) {
    if (rollingSessionId.isNotEmpty) {
      _sessionId = rollingSessionId;
      _accumulatedMs = rollingAccumulatedMs;
      _segmentCount = rollingSegmentIndex;
      if (!currentRollingEnabled) {
        if (!requirePositiveProgressForEnable ||
            rollingAccumulatedMs > 0 ||
            rollingSegmentIndex > 1) {
          return true;
        }
      }
      return false;
    }
    if (clearWhenEmpty) {
      clearSession();
    }
    return false;
  }

  /// Allocates the next generation seed, honoring explicit [preferredSeed]
  /// values (including valid `0`) and skipping pinned seeds so subsequent
  /// `skipNext()` or prebuffer calls never duplicate them.
  int allocateSeed({int? preferredSeed}) {
    if (preferredSeed != null) {
      final chosen = preferredSeed & 0xFFFFFFFF;
      _pinnedSeedsToSkip.remove(chosen);
      _pinnedSeedsToSkip.add(chosen);
      if (_pinnedSeedsToSkip.length > _maxPinnedSeeds) {
        _pinnedSeedsToSkip.removeAt(0);
      }
      if ((_nextSeed & 0xFFFFFFFF) == chosen) {
        _nextSeed = (chosen + 1) & 0xFFFFFFFF;
      }
      return chosen;
    }
    while (_pinnedSeedsToSkip.contains(_nextSeed & 0xFFFFFFFF)) {
      _nextSeed = (_nextSeed + 1) & 0xFFFFFFFF;
    }
    final allocated = _nextSeed & 0xFFFFFFFF;
    _nextSeed = (allocated + 1) & 0xFFFFFFFF;
    return allocated;
  }
}
