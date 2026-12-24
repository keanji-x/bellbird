import '../../../core/platform/tts_platform_channel.dart';
import '../player/music_radio_models.dart';
import 'music_favorites_state.dart';

/// Coordinates native WAV favorites queries, saves, promotions, and deletions
/// while guarding against out-of-order list refreshes via a monotonic sequence.
class MusicFavoritesController {
  MusicFavoritesController({
    required this.bridge,
    required this.state,
    required this._onChanged,
  });

  final VoicePlatformBridge bridge;
  final MusicFavoritesState state;
  final void Function() _onChanged;

  int _loadSeq = 0;
  bool _disposed = false;

  Future<void> loadFavorites({bool Function()? isStale}) async {
    final seq = ++_loadSeq;
    final list = await bridge.musicListFavorites();
    if (_disposed || seq != _loadSeq || (isStale?.call() ?? false)) {
      return;
    }
    state.setFavorites(list);
    _onChanged();
  }

  Future<bool> saveClip({
    required String segmentId,
    required String title,
    required String presetId,
    required int seed,
    required int bpm,
    required String caption,
    required String? lyricId,
    int seconds = 30,
  }) async {
    if (_disposed || state.savingFavorite) return false;
    final safeTitle = sanitizeFavoriteTitle(title);
    state.beginSave();
    _onChanged();
    try {
      final res = await bridge.musicSaveFavoriteWav(
        title: safeTitle.isEmpty ? presetId : safeTitle,
        presetId: presetId,
        seed: seed,
        bpm: bpm,
        caption: caption,
        seconds: seconds,
        lyricId: lyricId,
      );
      if (_disposed) return false;
      if (res.ok) {
        state.linkSegmentFavorite(segmentId, res.favorite?.id ?? '');
        await loadFavorites();
        if (_disposed) return false;
        state.showTransientBanner(failed: false, onExpired: _onChanged);
        return true;
      }
      state.showTransientBanner(failed: true, onExpired: _onChanged);
      return false;
    } finally {
      state.endSave();
      _onChanged();
    }
  }

  Future<bool> promoteCached(String id) async {
    if (_disposed || id.trim().isEmpty || state.savingFavorite) {
      return false;
    }
    state.beginSave();
    _onChanged();
    try {
      final res = await bridge.musicPromoteCachedToFavorite(id);
      if (_disposed) return false;
      if (res.ok) {
        state.linkSegmentFavorite(id, res.favorite?.id ?? '');
        await loadFavorites();
        if (_disposed) return false;
        state.showTransientBanner(failed: false, onExpired: _onChanged);
        return true;
      }
      state.showTransientBanner(failed: true, onExpired: _onChanged);
      return false;
    } finally {
      state.endSave();
      _onChanged();
    }
  }

  Future<bool> deleteFavorite(
    String id, {
    required Future<void> Function() onDeleted,
  }) async {
    if (_disposed || id.trim().isEmpty) return false;
    final deleted = await bridge.musicDeleteFavorite(id);
    if (_disposed || !deleted) return false;
    ++_loadSeq;
    state.unlinkFavorite(id);
    await onDeleted();
    await loadFavorites();
    return true;
  }

  void dispose() {
    _disposed = true;
    state.dispose();
  }
}
