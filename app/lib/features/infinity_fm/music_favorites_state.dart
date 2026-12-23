import 'dart:async';

import 'music_radio_models.dart';

/// Encapsulates saved WAV favorites metadata, segment-to-favorite highlight
/// mapping, save-in-progress state, and transient feedback banner timers.
class MusicFavoritesState {
  MusicFavoritesState({required this.savedBannerDuration});

  final Duration savedBannerDuration;
  final Map<String, String> _segmentFavoriteIds = <String, String>{};

  List<MusicFavorite> _favorites = const [];
  bool _savingFavorite = false;
  bool _savedBannerActive = false;
  bool _saveFailedBanner = false;
  Timer? _bannerTimer;
  bool _disposed = false;

  List<MusicFavorite> get favorites => _favorites;
  bool get savingFavorite => _savingFavorite;
  bool get savedBannerActive => _savedBannerActive;
  bool get saveFailedBanner => _saveFailedBanner;

  bool isSegmentFavorited(String segmentId) =>
      segmentId.isNotEmpty && _segmentFavoriteIds.containsKey(segmentId);

  void setFavorites(List<MusicFavorite> list) {
    _favorites = list;
  }

  void linkSegmentFavorite(String segmentId, String favoriteId) {
    if (segmentId.isNotEmpty && favoriteId.isNotEmpty) {
      _segmentFavoriteIds[segmentId] = favoriteId;
    }
  }

  void unlinkFavorite(String favoriteId) {
    _segmentFavoriteIds.removeWhere((_, favId) => favId == favoriteId);
  }

  void clearLyricId(String lyricId) {
    _favorites = List<MusicFavorite>.unmodifiable([
      for (final f in _favorites)
        if (f.lyricId == lyricId)
          MusicFavorite(
            id: f.id,
            title: f.title,
            presetId: f.presetId,
            seed: f.seed,
            bpm: f.bpm,
            caption: f.caption,
            durationMs: f.durationMs,
            sizeBytes: f.sizeBytes,
            createdAtMs: f.createdAtMs,
            lyricId: null,
          )
        else
          f,
    ]);
  }

  void beginSave() {
    _savingFavorite = true;
    _saveFailedBanner = false;
  }

  void endSave() {
    _savingFavorite = false;
  }

  void showTransientBanner({
    required bool failed,
    required void Function() onExpired,
  }) {
    _bannerTimer?.cancel();
    _savedBannerActive = !failed;
    _saveFailedBanner = failed;
    _bannerTimer = Timer(savedBannerDuration, () {
      if (_disposed) return;
      _savedBannerActive = false;
      _saveFailedBanner = false;
      _bannerTimer = null;
      onExpired();
    });
  }

  void clearBanner() {
    _bannerTimer?.cancel();
    _bannerTimer = null;
    _savedBannerActive = false;
    _saveFailedBanner = false;
  }

  void dispose() {
    _disposed = true;
    _bannerTimer?.cancel();
    _bannerTimer = null;
  }
}
