/// Synchronous O(1) station readiness snapshot and epoch-fenced cold-intro tracker.
library;

import 'endless_radio_scheduler.dart';
import 'music_radio_models.dart';

enum StationReadiness { ready, loading, cold }

enum ColdIntroJobState { idle, warming, generating, cached, failed, cancelled }

class MusicStationReadinessIndex {
  Map<String, StationReadiness> _snapshot = const <String, StationReadiness>{};
  ColdIntroJobState _coldIntroState = ColdIntroJobState.idle;
  String? _coldIntroStationId, _coldIntroJobId, _coldIntroSegmentId;

  Map<String, StationReadiness> get snapshot => _snapshot;
  ColdIntroJobState get coldIntroState => _coldIntroState;
  String? get coldIntroStationId => _coldIntroStationId;
  String? get coldIntroJobId => _coldIntroJobId;
  String? get coldIntroSegmentId => _coldIntroSegmentId;
  bool get hasActiveColdIntro =>
      _coldIntroState == ColdIntroJobState.warming ||
      _coldIntroState == ColdIntroJobState.generating;
  StationReadiness readinessFor(String stationId) =>
      _snapshot[stationId] ?? StationReadiness.cold;

  void beginColdIntro({
    required String stationId,
    required String jobId,
    required String segmentId,
  }) {
    _coldIntroState = ColdIntroJobState.warming;
    _coldIntroStationId = stationId;
    _coldIntroJobId = jobId;
    _coldIntroSegmentId = segmentId;
  }

  void clearColdIntro({ColdIntroJobState state = ColdIntroJobState.cancelled}) {
    _coldIntroState = state;
    _coldIntroStationId = _coldIntroJobId = _coldIntroSegmentId = null;
  }

  /// Applies an epoch-fenced `productionJobEvent`. Returns `true` if accepted.
  bool applyProductionJobEvent(
    MusicPlaybackEvent event, {
    required int currentSessionEpoch,
  }) {
    if (!event.productionJobEvent ||
        event.productionSessionEpoch < currentSessionEpoch) {
      return false;
    }
    if (_coldIntroJobId != null &&
        event.productionJobId.isNotEmpty &&
        event.productionJobId != _coldIntroJobId) {
      return false;
    }
    final nextState = switch (event.productionJobState) {
      'warming' => ColdIntroJobState.warming,
      'generating' => ColdIntroJobState.generating,
      'cached' => event.productionCacheCommitted
          ? ColdIntroJobState.cached
          : ColdIntroJobState.failed,
      'failed' || 'error' => ColdIntroJobState.failed,
      'cancelled' || 'canceled' => ColdIntroJobState.cancelled,
      _ => null,
    };
    if (nextState == null) return false;
    _coldIntroState = nextState;
    if (event.productionJobId.isNotEmpty) _coldIntroJobId = event.productionJobId;
    if (event.segmentId.isNotEmpty) _coldIntroSegmentId = event.segmentId;
    if (event.presetId.isNotEmpty) _coldIntroStationId = event.presetId;
    return true;
  }

  void recompute({
    required Iterable<FmStation> stations,
    required Iterable<MusicFavorite> favorites,
    required Iterable<MusicCachedTrack> recentTracks,
    String? activeGeneratingStationId,
    String? activeColdIntroStationId,
    String thermalLevel = 'normal',
    List<String> recentCanonicalIds = const [],
    Set<String> Function(FmStation station)? allowedPoolLyricIdsFor,
  }) {
    final catalog = EndlessRadioScheduler.buildUnifiedCatalog(
      favorites: favorites.map((f) => f.toCatalogTrack(fallbackIsVocal: false)),
      history: recentTracks.map((t) => t.toCatalogTrack()),
    );
    final loadingIntroId = activeColdIntroStationId ??
        (hasActiveColdIntro ? _coldIntroStationId : null);
    _snapshot = Map<String, StationReadiness>.unmodifiable({
      for (final st in stations)
        st.id: EndlessRadioScheduler.hasEligibleLocalForThermal(
              catalog: catalog,
              presetId: st.id,
              wantVocal: false,
              recentCanonicalIds: recentCanonicalIds,
              thermalLevel: thermalLevel,
              allowedPoolLyricIds: allowedPoolLyricIdsFor?.call(st) ?? const {},
            )
            ? StationReadiness.ready
            : (st.id == activeGeneratingStationId || st.id == loadingIntroId)
            ? StationReadiness.loading
            : StationReadiness.cold,
    });
  }
}
