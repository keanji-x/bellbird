import 'music_radio_models.dart';

/// Tracks native event sequence ordering and the `activate()` snapshot window
/// so stale `musicGetState()` responses can never roll live playback state
/// backwards across an automatic transition.
class MusicSessionReattachTracker {
  int _lastStateEventSeq = 0;
  bool _receivedLiveEventSinceActivate = false;
  bool _awaitingInitialSnapshot = false;
  bool _awaitingActivateFinalize = false;
  int _activateGen = 0;
  MusicPlaybackEvent? _latestLiveEventDuringActivate;
  String? _latestActivatePresetId;

  int get lastStateEventSeq => _lastStateEventSeq;
  bool get awaitingInitialSnapshot => _awaitingInitialSnapshot;
  bool get awaitingActivateFinalize => _awaitingActivateFinalize;
  String? get latestActivatePresetId => _latestActivatePresetId;

  /// Resets tracking strictly before subscribing to the native event stream.
  int beginActivate() {
    _lastStateEventSeq = 0;
    _receivedLiveEventSinceActivate = false;
    _awaitingInitialSnapshot = true;
    _awaitingActivateFinalize = true;
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
    return ++_activateGen;
  }

  /// Clears sequence & snapshot state on `deactivate()`.
  void resetForDeactivate() {
    _lastStateEventSeq = 0;
    _receivedLiveEventSinceActivate = false;
    clearWindow();
  }

  /// Closes any in-flight `activate()` snapshot window when an operation
  /// supersedes it.
  void clearWindow() {
    _awaitingInitialSnapshot = false;
    _awaitingActivateFinalize = false;
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
  }

  /// Marks the `activate()` future finished if [gen] is still current.
  void finishActivate(int gen) {
    if (gen == _activateGen) {
      _awaitingInitialSnapshot = false;
      _awaitingActivateFinalize = false;
    }
  }

  void completeInitialSnapshot() {
    _awaitingInitialSnapshot = false;
  }

  void markLiveEventReceived() {
    _receivedLiveEventSinceActivate = true;
  }

  /// Gates an initial `musicGetState()` snapshot against live events that may
  /// have arrived while the async read was in flight.
  bool acceptInitialSnapshot(
    MusicPlaybackEvent snapshot, {
    required bool isOneShot,
  }) {
    if (isOneShot) return true;
    if (!_awaitingInitialSnapshot) return false;
    if (snapshot.eventSeq > 0) {
      if (snapshot.eventSeq <= _lastStateEventSeq) return false;
      _lastStateEventSeq = snapshot.eventSeq;
      return true;
    }
    return !_receivedLiveEventSinceActivate;
  }

  /// Checks and advances the monotonic sequence watermark for live events.
  ({bool accepted, bool strictlyNewer}) acceptLiveEventSeq(
    int eventSeq, {
    required bool isOneShot,
  }) {
    if (isOneShot || eventSeq <= 0) {
      return (accepted: true, strictlyNewer: false);
    }
    if (eventSeq <= _lastStateEventSeq) {
      return (accepted: false, strictlyNewer: false);
    }
    _lastStateEventSeq = eventSeq;
    return (accepted: true, strictlyNewer: true);
  }

  /// Tracks the latest accepted state snapshot during `activate()`, retaining
  /// `presetId` only across updates for the same segment ID.
  void recordActivateEvent(
    MusicPlaybackEvent event, {
    required bool eligible,
  }) {
    if (!_awaitingActivateFinalize || !eligible) return;
    final prev = _latestLiveEventDuringActivate;
    if (event.presetId.isNotEmpty) {
      _latestActivatePresetId = event.presetId;
    } else if (prev != null &&
        event.segmentId.isNotEmpty &&
        prev.segmentId.isNotEmpty &&
        event.segmentId != prev.segmentId) {
      _latestActivatePresetId = null;
    }
    _latestLiveEventDuringActivate = event;
  }

  /// Consumes and clears the latest snapshot captured during `activate()`.
  ({MusicPlaybackEvent? snapshot, String? presetId}) takeActivateSnapshot() {
    final result = (
      snapshot: _latestLiveEventDuringActivate,
      presetId: _latestActivatePresetId,
    );
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
    return result;
  }
}
