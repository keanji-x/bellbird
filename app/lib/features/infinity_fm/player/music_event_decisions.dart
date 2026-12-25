/// Pure-Dart session-restore classification helper extracted from `MusicRadioController`.
library;

enum RestoredSessionKind { cachedSingle, favorite, probe, continuous, none }

RestoredSessionKind classifyRestoredSession({
  required String activeSegmentId,
  required String resolvedPresetId,
  required bool matchesSavedFavorite,
  String activeTrackSource = '',
  bool? activeContinuousRadio,
}) {
  final isCachedSingle =
      activeTrackSource == 'cached' && activeContinuousRadio == false;
  if (isCachedSingle) {
    return RestoredSessionKind.cachedSingle;
  }
  final isFavorite =
      (activeTrackSource == 'favorite' && activeContinuousRadio == false) ||
      (activeContinuousRadio != true &&
          (resolvedPresetId == 'favorite' || matchesSavedFavorite));
  if (isFavorite) {
    return RestoredSessionKind.favorite;
  }
  if (activeSegmentId.startsWith('probe_')) {
    return RestoredSessionKind.probe;
  }
  return activeSegmentId.isNotEmpty
      ? RestoredSessionKind.continuous
      : RestoredSessionKind.none;
}
