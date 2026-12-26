import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';
import '../player/music_station_playlist.dart';
import '../player/music_take_registry.dart' show TakeFavoriteStatus;
import '../studio/braun_tactile_controls.dart';
import '../studio/fm_station_store.dart';
import '../studio/lyrics_notebook.dart';

export '../player/music_station_playlist.dart'
    show StationPlaylistEntry, StationPlaylistEntrySource;

final RegExp _playlistGuillemetPairRe = RegExp(r'《([^《》]*)》');

/// Strips filesystem path leaks and `《...》` book-title marks (including
/// partial patterns such as `《末班车》 #2`).
String cleanPlaylistDisplayTitle(String raw) {
  var cleaned = sanitizeFavoriteTitle(raw);
  while (_playlistGuillemetPairRe.hasMatch(cleaned)) {
    cleaned = cleaned.replaceAllMapped(
      _playlistGuillemetPairRe,
      (m) => m.group(1)!,
    );
  }
  return cleaned.replaceAll('《', '').replaceAll('》', '').trim();
}

const int _kMaxEpochMs = 8640000000000000;

/// Formats a persisted epoch millisecond timestamp as local `MM/DD HH:mm`
/// (e.g. `12/26 14:32`), or returns an empty string when unset or invalid.
String formatRadioCreatedAt(int createdAtMs) {
  if (createdAtMs <= 0 || createdAtMs > _kMaxEpochMs) return '';
  final dt = DateTime.fromMillisecondsSinceEpoch(createdAtMs).toLocal();
  String two(int v) => v.toString().padLeft(2, '0');
  return '${two(dt.month)}/${two(dt.day)} ${two(dt.hour)}:${two(dt.minute)}';
}

int _earliestPositiveMs(int a, int b) {
  if (a > 0 && b > 0) return a < b ? a : b;
  if (a > 0) return a;
  if (b > 0) return b;
  return 0;
}

/// Resolves the earliest persisted creation timestamp for a playlist entry,
/// also scanning [recentTracks] for duplicate cached copies of the same track
/// so Station Playlist and Favorites always display the exact same timestamp.
/// Returns `0` for live segments that have not yet been persisted.
int playlistEntryCreatedAtMs(
  StationPlaylistEntry entry, [
  Iterable<MusicCachedTrack> recentTracks = const [],
]) {
  var earliest = _earliestPositiveMs(
    entry.cachedTrack?.createdAtMs ?? 0,
    entry.favorite?.createdAtMs ?? 0,
  );
  final entryCanon = entry.canonicalId.isNotEmpty
      ? entry.canonicalId
      : (entry.favorite?.toCatalogTrack(fallbackIsVocal: false).canonicalId ??
            entry.cachedTrack?.toCatalogTrack().canonicalId ??
            '');
  final ids = <String>{
    if (entry.cachedTrackId != null && entry.cachedTrackId!.isNotEmpty)
      entry.cachedTrackId!,
    if (entry.favoriteId != null && entry.favoriteId!.isNotEmpty)
      entry.favoriteId!,
  };
  for (final track in recentTracks) {
    if (track.createdAtMs <= 0) continue;
    final matchesId = track.id.isNotEmpty && ids.contains(track.id);
    final matchesCanon =
        entryCanon.isNotEmpty && track.toCatalogTrack().canonicalId == entryCanon;
    if (matchesId || matchesCanon) {
      earliest = _earliestPositiveMs(earliest, track.createdAtMs);
    }
  }
  return earliest;
}

/// Resolves the earliest persisted creation timestamp for [fav], checking any
/// matching cached track (by storage ID or canonical ID) so Favorites and
/// Station Playlist always display the exact same creation timestamp.
int resolveFavoriteCreatedAtMs(
  MusicFavorite fav,
  Iterable<MusicCachedTrack> recentTracks,
) {
  var earliest = fav.createdAtMs > 0 ? fav.createdAtMs : 0;
  final favCanon = fav.toCatalogTrack(fallbackIsVocal: false).canonicalId;
  for (final track in recentTracks) {
    if (track.createdAtMs <= 0) continue;
    final matchesId = fav.id.isNotEmpty && track.id == fav.id;
    final matchesCanon =
        favCanon.isNotEmpty && track.toCatalogTrack().canonicalId == favCanon;
    if (matchesId || matchesCanon) {
      earliest = _earliestPositiveMs(earliest, track.createdAtMs);
    }
  }
  return earliest;
}

bool _showFilledHeart(StationPlaylistEntry entry) =>
    entry.isFavorited ||
    entry.favoriteStatus == TakeFavoriteStatus.saved ||
    entry.favoriteStatus == TakeFavoriteStatus.pendingEof ||
    entry.favoriteStatus == TakeFavoriteStatus.saving;

StationPlaylistEntry _copyEntryWithFavorite(
  StationPlaylistEntry entry, {
  required bool isFavorited,
  required TakeFavoriteStatus favoriteStatus,
  bool clearFavorite = false,
}) => StationPlaylistEntry(
  key: entry.key,
  canonicalId: entry.canonicalId,
  source: entry.source,
  stationId: entry.stationId,
  title: entry.title,
  durationMs: entry.durationMs,
  bpm: entry.bpm,
  lyricId: entry.lyricId,
  isVocal: entry.isVocal,
  isCurrent: entry.isCurrent,
  isPlaying: entry.isPlaying,
  isGenerating: entry.isGenerating,
  isFavorited: isFavorited,
  favoriteStatus: favoriteStatus,
  lastPlayedAtMs: entry.lastPlayedAtMs,
  cachedTrackId: entry.cachedTrackId,
  favoriteId: clearFavorite ? null : entry.favoriteId,
  liveSegmentId: entry.liveSegmentId,
  favorite: clearFavorite ? null : entry.favorite,
  cachedTrack: entry.cachedTrack,
);

/// In-sheet navigation views inside the refactored station playlist drawer.
enum RadioLibrarySheetView { stationPlaylist, favorites, lyrics }

/// Unified station playlist & archive drawer supporting 3 in-place views
/// (`stationPlaylist` / `favorites` / `lyrics`) with zero stacked modals.
///
/// Legacy callers that omit [stationPlaylist] and [liveStationPlaylist] keep
/// the classic two-tab `Songs | Lyrics` presentation.
Future<void> showRadioStationLibrarySheet({
  required BuildContext context,
  required MorandiPalette palette,
  List<MusicFavorite> favorites = const [],
  List<MusicCachedTrack> recentTracks = const [],
  required List<LyricDraft> lyrics,
  List<FmStation> stations = FmStation.defaultStations,
  FmStationStore? stationStore,
  required String? playingFavoriteId,
  MusicPlaybackState playbackState = MusicPlaybackState.idle,
  Listenable? listenable,
  List<MusicFavorite> Function()? liveFavorites,
  List<MusicCachedTrack> Function()? liveRecentTracks,
  List<LyricDraft> Function()? liveLyrics,
  List<FmStation> Function()? liveStations,
  String? Function()? livePlayingFavoriteId,
  MusicPlaybackState Function()? livePlaybackState,
  required ValueChanged<String> onPlayFavorite,
  required Future<bool> Function(String id) onDeleteFavorite,
  ValueChanged<MusicFavorite>? onShareFavorite,
  VoidCallback? onImportPoster,
  ValueChanged<String>? onPlayCachedTrack,
  Future<bool> Function(String id)? onPromoteCachedToFavorite,
  required ValueChanged<LyricDraft> onSelectLyric,
  required VoidCallback onSwitchToInstrumental,
  VoidCallback? onCreateLyric,
  Future<bool> Function(String id)? onDeleteLyric,
  ValueChanged<LyricDraft>? onEditDraft,
  int initialTab = 0,
  String? initialLyricFilterId,
  RadioLibrarySheetView? initialView,
  String? stationTitle,
  String? Function()? liveStationTitle,
  List<StationPlaylistEntry>? stationPlaylist,
  List<StationPlaylistEntry> Function()? liveStationPlaylist,
  Future<bool> Function(StationPlaylistEntry entry)?
  onPlayOrTogglePlaylistEntry,
  Future<bool> Function(StationPlaylistEntry entry)?
  onTogglePlaylistEntryFavorite,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _RadioArchiveSheetContent(
        palette: palette,
        favorites: favorites,
        recentTracks: recentTracks,
        lyrics: lyrics,
        stations: stations,
        stationStore: stationStore,
        playingFavoriteId: playingFavoriteId,
        playbackState: playbackState,
        listenable: listenable,
        liveFavorites: liveFavorites,
        liveRecentTracks: liveRecentTracks,
        liveLyrics: liveLyrics,
        liveStations: liveStations,
        livePlayingFavoriteId: livePlayingFavoriteId,
        livePlaybackState: livePlaybackState,
        initialTab: initialTab,
        initialLyricFilterId: initialLyricFilterId,
        initialView: initialView,
        stationTitle: stationTitle,
        liveStationTitle: liveStationTitle,
        stationPlaylist: stationPlaylist,
        liveStationPlaylist: liveStationPlaylist,
        onPlayOrTogglePlaylistEntry: onPlayOrTogglePlaylistEntry,
        onTogglePlaylistEntryFavorite: onTogglePlaylistEntryFavorite,
        onPlayFavorite: onPlayFavorite,
        onDeleteFavorite: onDeleteFavorite,
        onShareFavorite: onShareFavorite,
        onImportPoster: onImportPoster,
        onPlayCachedTrack: onPlayCachedTrack,
        onPromoteCachedToFavorite: onPromoteCachedToFavorite,
        onSelectLyric: (d) {
          Navigator.of(ctx).pop();
          onSelectLyric(d);
        },
        onSwitchToInstrumental: () {
          Navigator.of(ctx).pop();
          onSwitchToInstrumental();
        },
        onCreateLyric: onCreateLyric == null
            ? null
            : () {
                Navigator.of(ctx).pop();
                onCreateLyric();
              },
        onDeleteLyric: onDeleteLyric,
        onEditDraft: onEditDraft == null
            ? null
            : (d) {
                Navigator.of(ctx).pop();
                onEditDraft(d);
              },
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _RadioArchiveSheetContent extends StatefulWidget {
  const _RadioArchiveSheetContent({
    required this.palette,
    required this.favorites,
    this.recentTracks = const [],
    required this.lyrics,
    required this.stations,
    this.stationStore,
    required this.playingFavoriteId,
    required this.playbackState,
    this.listenable,
    this.liveFavorites,
    this.liveRecentTracks,
    this.liveLyrics,
    this.liveStations,
    this.livePlayingFavoriteId,
    this.livePlaybackState,
    required this.initialTab,
    required this.initialLyricFilterId,
    this.initialView,
    this.stationTitle,
    this.liveStationTitle,
    this.stationPlaylist,
    this.liveStationPlaylist,
    this.onPlayOrTogglePlaylistEntry,
    this.onTogglePlaylistEntryFavorite,
    required this.onPlayFavorite,
    required this.onDeleteFavorite,
    this.onShareFavorite,
    this.onImportPoster,
    this.onPlayCachedTrack,
    this.onPromoteCachedToFavorite,
    required this.onSelectLyric,
    required this.onSwitchToInstrumental,
    this.onCreateLyric,
    this.onDeleteLyric,
    this.onEditDraft,
  });

  final MorandiPalette palette;
  final List<MusicFavorite> favorites;
  final List<MusicCachedTrack> recentTracks;
  final List<LyricDraft> lyrics;
  final List<FmStation> stations;
  final FmStationStore? stationStore;
  final String? playingFavoriteId;
  final MusicPlaybackState playbackState;
  final Listenable? listenable;
  final List<MusicFavorite> Function()? liveFavorites;
  final List<MusicCachedTrack> Function()? liveRecentTracks;
  final List<LyricDraft> Function()? liveLyrics;
  final List<FmStation> Function()? liveStations;
  final String? Function()? livePlayingFavoriteId;
  final MusicPlaybackState Function()? livePlaybackState;
  final int initialTab;
  final String? initialLyricFilterId;
  final RadioLibrarySheetView? initialView;
  final String? stationTitle;
  final String? Function()? liveStationTitle;
  final List<StationPlaylistEntry>? stationPlaylist;
  final List<StationPlaylistEntry> Function()? liveStationPlaylist;
  final Future<bool> Function(StationPlaylistEntry entry)?
  onPlayOrTogglePlaylistEntry;
  final Future<bool> Function(StationPlaylistEntry entry)?
  onTogglePlaylistEntryFavorite;
  final ValueChanged<String> onPlayFavorite;
  final Future<bool> Function(String id) onDeleteFavorite;
  final ValueChanged<MusicFavorite>? onShareFavorite;
  final VoidCallback? onImportPoster;
  final ValueChanged<String>? onPlayCachedTrack;
  final Future<bool> Function(String id)? onPromoteCachedToFavorite;
  final ValueChanged<LyricDraft> onSelectLyric;
  final VoidCallback onSwitchToInstrumental;
  final VoidCallback? onCreateLyric;
  final Future<bool> Function(String id)? onDeleteLyric;
  final ValueChanged<LyricDraft>? onEditDraft;

  @override
  State<_RadioArchiveSheetContent> createState() =>
      _RadioArchiveSheetContentState();
}

class _RadioArchiveSheetContentState extends State<_RadioArchiveSheetContent> {
  late bool _playlistModeEnabled;
  late RadioLibrarySheetView _view;
  late int _tabIndex;
  late List<StationPlaylistEntry> _stationPlaylist;
  late List<MusicFavorite> _favorites;
  late List<LyricDraft> _lyrics;
  late String? _activeFavId;
  late MusicPlaybackState _favState;
  late String? _lyricFilterId;
  final Set<String> _togglingFavoriteKeys = <String>{};
  int _viewEpoch = 0;
  int _playRequestSeq = 0;
  bool _recentExpanded = false;
  String? _actionError;

  bool get _isLive => widget.listenable != null;

  @override
  void initState() {
    super.initState();
    _tabIndex = widget.initialTab.clamp(0, 1);
    _playlistModeEnabled =
        widget.stationPlaylist != null ||
        widget.liveStationPlaylist != null ||
        widget.initialView == RadioLibrarySheetView.stationPlaylist;
    if (widget.initialView != null) {
      _view = widget.initialView!;
    } else if (widget.initialLyricFilterId != null) {
      _view = RadioLibrarySheetView.favorites;
    } else if (widget.initialTab == 1) {
      _view = RadioLibrarySheetView.lyrics;
    } else if (widget.stationPlaylist != null ||
        widget.liveStationPlaylist != null) {
      _view = RadioLibrarySheetView.stationPlaylist;
    } else {
      _view = RadioLibrarySheetView.favorites;
    }
    _stationPlaylist = List<StationPlaylistEntry>.of(
      widget.stationPlaylist ?? const [],
    );
    _favorites = List<MusicFavorite>.of(widget.favorites);
    _lyrics = List<LyricDraft>.of(widget.lyrics);
    _activeFavId = widget.playingFavoriteId;
    _favState = widget.playbackState;
    _lyricFilterId = widget.initialLyricFilterId;
  }

  List<StationPlaylistEntry> get _effectivePlaylist =>
      widget.liveStationPlaylist != null
      ? widget.liveStationPlaylist!()
      : _stationPlaylist;

  String get _effectiveStationTitle {
    final live = widget.liveStationTitle?.call()?.trim();
    if (live != null && live.isNotEmpty) return live;
    return (widget.stationTitle ?? '').trim();
  }

  void _openSubView(RadioLibrarySheetView target) {
    HapticFeedback.selectionClick();
    setState(() {
      _viewEpoch++;
      _actionError = null;
      _view = target;
      if (target == RadioLibrarySheetView.favorites) {
        _tabIndex = 0;
      } else if (target == RadioLibrarySheetView.lyrics) {
        _tabIndex = 1;
      }
    });
  }

  void _goBackToPlaylist() {
    HapticFeedback.selectionClick();
    setState(() {
      _viewEpoch++;
      _actionError = null;
      _lyricFilterId = null;
      _view = RadioLibrarySheetView.stationPlaylist;
    });
  }

  Future<void> _handlePlaylistRowTap(StationPlaylistEntry entry) async {
    final cb = widget.onPlayOrTogglePlaylistEntry;
    if (entry.isGenerating || cb == null) return;
    HapticFeedback.selectionClick();
    final originView = _view;
    final originEpoch = _viewEpoch;
    final reqSeq = ++_playRequestSeq;
    if (_actionError != null) {
      setState(() => _actionError = null);
    }
    var ok = false;
    try {
      ok = await cb(entry);
    } catch (_) {
      ok = false;
    }
    if (!ok &&
        mounted &&
        reqSeq == _playRequestSeq &&
        _view == originView &&
        _viewEpoch == originEpoch) {
      setState(
        () => _actionError = AppStrings.of(context).radioFavoritePlayFailed,
      );
    }
  }

  Future<void> _togglePlaylistFavorite(StationPlaylistEntry entry) async {
    final cb = widget.onTogglePlaylistEntryFavorite;
    if (cb == null ||
        _togglingFavoriteKeys.contains(entry.key) ||
        entry.favoriteStatus == TakeFavoriteStatus.pendingEof ||
        entry.favoriteStatus == TakeFavoriteStatus.saving) {
      return;
    }
    HapticFeedback.selectionClick();
    final originView = _view;
    final originEpoch = _viewEpoch;
    setState(() {
      _togglingFavoriteKeys.add(entry.key);
      _actionError = null;
    });
    var ok = false;
    try {
      ok = await cb(entry);
    } catch (_) {
      ok = false;
    } finally {
      if (mounted) {
        setState(() {
          _togglingFavoriteKeys.remove(entry.key);
          if (ok && widget.liveStationPlaylist == null) {
            final nextFav = !_showFilledHeart(entry);
            final idx = _stationPlaylist.indexWhere((e) => e.key == entry.key);
            if (idx >= 0) {
              _stationPlaylist[idx] = _copyEntryWithFavorite(
                _stationPlaylist[idx],
                isFavorited: nextFav,
                favoriteStatus: nextFav
                    ? TakeFavoriteStatus.saved
                    : TakeFavoriteStatus.notFavorited,
                clearFavorite: !nextFav,
              );
            }
          }
          if (!ok && _view == originView && _viewEpoch == originEpoch) {
            _actionError = AppStrings.of(context).radioStudioSaveFailed;
          }
        });
      }
    }
  }

  List<MusicFavorite> get _effectiveFavorites =>
      widget.liveFavorites != null ? widget.liveFavorites!() : _favorites;

  List<MusicCachedTrack> get _effectiveRecentTracks => _isLive
      ? (widget.liveRecentTracks?.call() ?? widget.recentTracks)
      : widget.recentTracks;

  List<LyricDraft> get _effectiveLyrics => _isLive
      ? (widget.liveLyrics?.call() ??
            widget.stationStore?.allLyrics ??
            widget.lyrics)
      : _lyrics;

  List<FmStation> get _effectiveStations => _isLive
      ? (widget.liveStations?.call() ??
            widget.stationStore?.stations ??
            widget.stations)
      : widget.stations;

  String? get _effectiveActiveFavId => _isLive
      ? (widget.livePlayingFavoriteId != null
            ? widget.livePlayingFavoriteId!()
            : widget.playingFavoriteId)
      : _activeFavId;

  MusicPlaybackState get _effectiveFavState => _isLive
      ? (widget.livePlaybackState != null
            ? widget.livePlaybackState!()
            : widget.playbackState)
      : _favState;

  FmStation? _stationFor(String id, List<FmStation> stations) =>
      widget.stationStore != null
      ? widget.stationStore!.findById(id)
      : stations.where((s) => s.id == id).firstOrNull;

  LyricDraft? _lyricFor(String? id, List<LyricDraft> lyrics) =>
      widget.stationStore != null
      ? widget.stationStore!.lyricById(id)
      : (id == null || id.isEmpty
            ? null
            : lyrics.where((l) => l.id == id).firstOrNull);

  void _clearDeletedFilterIfNeeded(String? staleId) {
    if (staleId == null) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && _lyricFilterId == staleId) {
        setState(() => _lyricFilterId = null);
      }
    });
  }

  Future<void> _deleteFavorite(String id) async {
    HapticFeedback.selectionClick();
    if (!await widget.onDeleteFavorite(id)) {
      if (mounted) {
        setState(
          () => _actionError = AppStrings.of(context).radioStudioSaveFailed,
        );
      }
      return;
    }
    if (!mounted) return;
    setState(() {
      _actionError = null;
      final removedFav = _effectiveFavorites
          .where((f) => f.id == id)
          .firstOrNull;
      final removedCanon = removedFav?.canonicalId ?? '';
      if (widget.liveFavorites == null) {
        _favorites = _favorites
            .where((f) => f.id != id)
            .toList(growable: false);
        if (_activeFavId == id) {
          _activeFavId = null;
          _favState = MusicPlaybackState.idle;
        }
      }
      if (widget.liveStationPlaylist == null) {
        final next = <StationPlaylistEntry>[];
        for (final item in _stationPlaylist) {
          final matches =
              item.favoriteId == id ||
              (removedCanon.isNotEmpty && item.canonicalId == removedCanon);
          if (!matches) {
            next.add(item);
          } else if (item.source == StationPlaylistEntrySource.favorite &&
              !item.isCurrent) {
            continue;
          } else {
            next.add(
              _copyEntryWithFavorite(
                item,
                isFavorited: false,
                favoriteStatus: TakeFavoriteStatus.notFavorited,
                clearFavorite: true,
              ),
            );
          }
        }
        _stationPlaylist = next;
      }
    });
  }

  Future<void> _deleteLyric(String id) async {
    final cb = widget.onDeleteLyric;
    if (cb == null) return;
    HapticFeedback.selectionClick();
    if (!await cb(id)) {
      if (mounted) {
        setState(
          () => _actionError = AppStrings.of(context).radioStudioSaveFailed,
        );
      }
      return;
    }
    if (!mounted) return;
    setState(() {
      _actionError = null;
      if (!_isLive) {
        _lyrics = _lyrics.where((d) => d.id != id).toList(growable: false);
      }
      if (_lyricFilterId == id) _lyricFilterId = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    if (widget.listenable != null) {
      return ListenableBuilder(
        listenable: widget.listenable!,
        builder: (context, _) => _buildSheet(context),
      );
    }
    return _buildSheet(context);
  }

  Widget _buildSheet(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final favorites = _effectiveFavorites;
    final lyrics = _effectiveLyrics;
    final stations = _effectiveStations;
    final activeFavId = _effectiveActiveFavId;
    final favState = _effectiveFavState;
    final danger = pal.danger;

    final isPlaylist =
        _playlistModeEnabled && _view == RadioLibrarySheetView.stationPlaylist;
    final isFavoritesSubView =
        _playlistModeEnabled && _view == RadioLibrarySheetView.favorites;
    final isLyricsSubView =
        _playlistModeEnabled && _view == RadioLibrarySheetView.lyrics;
    final canGoBackToPlaylist = _playlistModeEnabled && !isPlaylist;

    final isSongs = _playlistModeEnabled ? isFavoritesSubView : _tabIndex == 0;
    final hasLyricCreate =
        (_playlistModeEnabled ? isLyricsSubView : !isSongs) &&
        widget.onCreateLyric != null;
    final hasSongImport = isSongs && widget.onImportPoster != null;

    final String headerTitle = _playlistModeEnabled
        ? (isPlaylist
              ? (_effectiveStationTitle.isNotEmpty
                    ? cleanPlaylistDisplayTitle(_effectiveStationTitle)
                    : s.radioLibraryArchiveTitle)
              : isFavoritesSubView
              ? s.radioMyFavoritesTitle
              : s.radioTabLyrics)
        : s.radioLibraryArchiveTitle;

    final String? primaryLabel = isPlaylist
        ? null
        : isSongs
        ? (hasSongImport ? s.radioImportPosterTooltip : null)
        : (hasLyricCreate
              ? (_playlistModeEnabled
                    ? s.radioWriteSongTitle
                    : '+ ${s.radioWriteLyricsEntry}')
              : null);
    final Key? primaryKey = isPlaylist
        ? null
        : isSongs
        ? (hasSongImport ? const Key('radio_library_import_poster_btn') : null)
        : (hasLyricCreate ? const Key('radio_lyrics_add_btn') : null);
    final VoidCallback? primaryAction = isPlaylist
        ? null
        : isSongs
        ? (hasSongImport
              ? () {
                  HapticFeedback.selectionClick();
                  widget.onImportPoster?.call();
                }
              : null)
        : widget.onCreateLyric;

    final Widget? leading = canGoBackToPlaylist
        ? Semantics(
            button: true,
            label: s.radioPlaylistBackTooltip,
            child: SizedBox(
              width: 44,
              height: 44,
              child: Material(
                color: Colors.transparent,
                child: InkWell(
                  key: const Key('radio_library_back_btn'),
                  borderRadius: BorderRadius.circular(22),
                  splashColor: pal.ink.withValues(alpha: 0.08),
                  highlightColor: pal.ink.withValues(alpha: 0.05),
                  onTap: _goBackToPlaylist,
                  child: Center(
                    child: PlayerIcon(
                      PlayerSymbol.back,
                      size: 20,
                      color: pal.ink,
                    ),
                  ),
                ),
              ),
            ),
          )
        : null;

    final Widget bodyContent = isPlaylist
        ? _buildStationPlaylist(
            s,
            pal,
            _effectivePlaylist,
            favorites,
            lyrics,
            _effectiveStationTitle,
          )
        : isSongs
        ? KeyedSubtree(
            key: _playlistModeEnabled
                ? const Key('radio_favorites_subview')
                : null,
            child: _buildSongs(
              s,
              pal,
              favorites,
              lyrics,
              stations,
              activeFavId,
              favState,
            ),
          )
        : KeyedSubtree(
            key: _playlistModeEnabled
                ? const Key('radio_lyrics_subview')
                : null,
            child: _buildLyrics(
              s,
              pal,
              favorites,
              _effectiveRecentTracks,
              lyrics,
              showInlineSwitch: !hasLyricCreate,
            ),
          );

    final hasFailedLiveFavorite =
        isPlaylist &&
        _effectivePlaylist.any(
          (e) => e.favoriteStatus == TakeFavoriteStatus.failed,
        );
    final displayedError =
        _actionError ??
        (hasFailedLiveFavorite ? s.radioStudioSaveFailed : null);

    return PopScope(
      canPop: !canGoBackToPlaylist,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && canGoBackToPlaylist) {
          _goBackToPlaylist();
        }
      },
      child: BraunSheetScaffold(
        key: const Key('radio_library_sheet'),
        palette: pal,
        title: headerTitle,
        leading: leading,
        onClose: _playlistModeEnabled ? () => Navigator.of(context).pop() : null,
        showDividers: !isPlaylist,
        primaryButtonLabel: primaryLabel,
        primaryButtonKey: primaryKey,
        onPrimaryPressed: primaryAction,
        secondaryLinkLabel: hasLyricCreate
            ? '${s.radioBackToInstrumental} ›'
            : null,
        secondaryLinkKey: hasLyricCreate
            ? const Key('radio_switch_instrumental_btn')
            : null,
        onSecondaryLink: hasLyricCreate
            ? () {
                HapticFeedback.selectionClick();
                widget.onSwitchToInstrumental();
              }
            : null,
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (!_playlistModeEnabled) ...[
                Row(
                  children: [
                    _tab(
                      pal: pal,
                      key: const Key('radio_tab_favorites'),
                      label: '${s.radioTabSongs} (${favorites.length})',
                      selected: isSongs,
                      onTap: () => setState(() {
                        _viewEpoch++;
                        _actionError = null;
                        _tabIndex = 0;
                        _view = RadioLibrarySheetView.favorites;
                      }),
                    ),
                    _tab(
                      pal: pal,
                      key: const Key('radio_tab_lyrics'),
                      label: '${s.radioTabLyrics} (${lyrics.length})',
                      selected: !isSongs,
                      onTap: () => setState(() {
                        _viewEpoch++;
                        _actionError = null;
                        _tabIndex = 1;
                        _view = RadioLibrarySheetView.lyrics;
                      }),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
              ],
              if (displayedError != null) ...[
                Text(
                  displayedError,
                  key: const Key('radio_library_action_error'),
                  style: TextStyle(color: danger, fontSize: 12),
                ),
                const SizedBox(height: 8),
              ],
              bodyContent,
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildStationPlaylist(
    AppStrings s,
    MorandiPalette pal,
    List<StationPlaylistEntry> entries,
    List<MusicFavorite> favorites,
    List<LyricDraft> lyrics,
    String stationTitleFallback,
  ) {
    final quickGlassFill = pal.isLight
        ? Colors.white.withValues(alpha: 0.58)
        : Colors.white.withValues(alpha: 0.06);
    final activeRowFill = pal.isLight
        ? Colors.white.withValues(alpha: 0.70)
        : Colors.white.withValues(alpha: 0.075);

    return Column(
      key: const Key('radio_station_playlist_view'),
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: _quickEntryCard(
                key: const Key('radio_open_favorites_subview_btn'),
                iconKey: const Key('radio_quick_favorites_icon'),
                pal: pal,
                fill: quickGlassFill,
                symbol: PlayerSymbol.heart,
                label: s.radioMyFavoritesTitle,
                count: favorites.length,
                onTap: () => _openSubView(RadioLibrarySheetView.favorites),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: _quickEntryCard(
                key: const Key('radio_open_lyrics_subview_btn'),
                pal: pal,
                fill: quickGlassFill,
                symbol: PlayerSymbol.music,
                label: s.radioTabLyrics,
                count: lyrics.length,
                onTap: () => _openSubView(RadioLibrarySheetView.lyrics),
              ),
            ),
          ],
        ),
        const SizedBox(height: 16),
        Padding(
          padding: const EdgeInsets.only(bottom: 8),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Flexible(
                child: Text(
                  s.radioStationPlaylistSection,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: pal.iconMuted,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    letterSpacing: 0.3,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Text(
                s.radioPlaylistTrackCount(entries.length),
                style: TextStyle(
                  color: pal.iconMuted,
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  fontFeatures: kTabularNums,
                ),
              ),
            ],
          ),
        ),
        if (entries.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 12),
            child: Text(
              s.radioPlaylistEmptyHint,
              textAlign: TextAlign.center,
              style: TextStyle(color: pal.iconMuted, fontSize: 13.5),
            ),
          )
        else
          for (var i = 0; i < entries.length; i++) ...[
            _playlistRow(
              s: s,
              pal: pal,
              entry: entries[i],
              activeRowFill: activeRowFill,
              stationTitleFallback: stationTitleFallback,
              showBottomDivider:
                  !entries[i].isCurrent &&
                  i < entries.length - 1 &&
                  !entries[i + 1].isCurrent,
            ),
            if (entries[i].isCurrent && i < entries.length - 1)
              const SizedBox(height: 6),
          ],
        const SizedBox(height: 14),
        Text(
          s.radioPlaylistCacheNote,
          textAlign: TextAlign.center,
          style: TextStyle(
            color: pal.iconMuted,
            fontSize: 11.5,
            height: 1.35,
          ),
        ),
      ],
    );
  }

  Widget _quickEntryCard({
    required Key key,
    Key? iconKey,
    required MorandiPalette pal,
    required Color fill,
    required PlayerSymbol symbol,
    required String label,
    required int count,
    required VoidCallback onTap,
  }) {
    return Semantics(
      button: true,
      label: '$label, $count',
      child: GestureDetector(
        key: key,
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: DecoratedBox(
          decoration: BoxDecoration(
            color: fill,
            borderRadius: BorderRadius.circular(12),
          ),
          child: SizedBox(
            height: 46,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12),
              child: Row(
                children: [
                  SizedBox(
                    width: 24,
                    child: Center(
                      child: PlayerIcon(
                        symbol,
                        key: iconKey,
                        size: 16,
                        color: pal.ink,
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      alignment: Alignment.centerLeft,
                      child: Text(
                        label,
                        maxLines: 1,
                        softWrap: false,
                        style: TextStyle(
                          color: pal.ink,
                          fontSize: 13.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 6),
                  Text(
                    '$count',
                    style: TextStyle(
                      color: pal.iconMuted,
                      fontSize: 12.5,
                      fontWeight: FontWeight.w500,
                      fontFeatures: kTabularNums,
                    ),
                  ),
                  const SizedBox(width: 4),
                  Text(
                    '›',
                    style: TextStyle(
                      color: pal.iconMuted,
                      fontSize: 16,
                      fontWeight: FontWeight.w400,
                      height: 1.0,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _playlistRow({
    required AppStrings s,
    required MorandiPalette pal,
    required StationPlaylistEntry entry,
    required Color activeRowFill,
    required String stationTitleFallback,
    required bool showBottomDivider,
  }) {
    final cleanedTitle = cleanPlaylistDisplayTitle(entry.title);
    final title = cleanedTitle.isNotEmpty
        ? cleanedTitle
        : cleanPlaylistDisplayTitle(stationTitleFallback);
    final statusBadge = entry.isGenerating
        ? s.radioStageArrange
        : entry.isPlaying
        ? s.radioNowPlayingBadge
        : s.radioPlaylistPausedBadge;
    final createdAtLabel = formatRadioCreatedAt(
      playlistEntryCreatedAtMs(entry, _effectiveRecentTracks),
    );
    final metaParts = <String>[
      if (entry.durationMs > 0 ||
          entry.source != StationPlaylistEntrySource.live)
        entry.formattedDuration,
      if (entry.bpm != null && entry.bpm! > 0) '${entry.bpm} BPM',
      if (createdAtLabel.isNotEmpty)
        createdAtLabel
      else if (entry.source == StationPlaylistEntrySource.live)
        s.radioPlaylistLiveTag,
    ];
    final subtitle = metaParts.join(' · ');
    final filled = _showFilledHeart(entry);
    final isFavBusy = _togglingFavoriteKeys.contains(entry.key);
    final heartLabel = filled
        ? s.radioUnfavoriteTrackTooltip
        : s.radioPromoteFavoriteTooltip;

    // Strictly static 0 fps icons: zero Ticker / AnimationController / spinner.
    final Widget leadingGlyph = entry.isCurrent
        ? Icon(
            entry.isGenerating
                ? Icons.more_horiz_rounded
                : entry.isPlaying
                ? Icons.graphic_eq_rounded
                : Icons.pause_rounded,
            key: Key('radio_playlist_leading_${entry.key}'),
            size: 18,
            color: pal.accent,
          )
        : Container(
            key: Key('radio_playlist_leading_${entry.key}'),
            width: 6,
            height: 6,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: entry.isVocal
                  ? pal.ink.withValues(alpha: 0.78)
                  : pal.iconMuted,
            ),
          );

    final rowInteractive =
        !entry.isGenerating && widget.onPlayOrTogglePlaylistEntry != null;
    final heartInteractive =
        !isFavBusy && widget.onTogglePlaylistEntryFavorite != null;

    final rowBody = DecoratedBox(
      decoration: entry.isCurrent
          ? BoxDecoration(
              color: activeRowFill,
              borderRadius: BorderRadius.circular(12),
            )
          : const BoxDecoration(),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 56),
        child: Row(
          children: [
            Expanded(
              child: Semantics(
                button: rowInteractive,
                enabled: rowInteractive,
                label: title,
                child: GestureDetector(
                  key: Key('radio_playlist_row_${entry.key}'),
                  behavior: HitTestBehavior.opaque,
                  onTap: rowInteractive
                      ? () => unawaited(_handlePlaylistRowTap(entry))
                      : null,
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(12, 10, 4, 10),
                    child: Row(
                      children: [
                        SizedBox(width: 24, child: Center(child: leadingGlyph)),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Wrap(
                                spacing: 6,
                                runSpacing: 2,
                                crossAxisAlignment: WrapCrossAlignment.center,
                                children: [
                                  Text(
                                    title,
                                    key: Key('radio_playlist_title_${entry.key}'),
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: pal.ink,
                                      fontSize: 14.5,
                                      fontWeight: entry.isCurrent
                                          ? FontWeight.w700
                                          : FontWeight.w500,
                                      height: 1.25,
                                    ),
                                  ),
                                  if (entry.isCurrent)
                                    Text(
                                      statusBadge,
                                      style: TextStyle(
                                        color: pal.accent,
                                        fontSize: 11.5,
                                        fontWeight: FontWeight.w600,
                                        height: 1.2,
                                      ),
                                    ),
                                ],
                              ),
                              if (subtitle.isNotEmpty) ...[
                                const SizedBox(height: 2),
                                Text(
                                  subtitle,
                                  key: Key('radio_playlist_meta_${entry.key}'),
                                  style: TextStyle(
                                    color: pal.iconMuted,
                                    fontSize: 12,
                                    fontWeight: FontWeight.w400,
                                    fontFeatures: kTabularNums,
                                    height: 1.25,
                                  ),
                                ),
                              ],
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.only(right: 12),
              child: Semantics(
                button: true,
                enabled: heartInteractive,
                toggled: filled,
                label: heartLabel,
                child: GestureDetector(
                  key: Key('radio_playlist_heart_${entry.key}'),
                  behavior: HitTestBehavior.opaque,
                  onTap: heartInteractive
                      ? () => unawaited(_togglePlaylistFavorite(entry))
                      : null,
                  child: SizedBox(
                    width: 44,
                    height: 44,
                    child: Center(
                      child: PlayerIcon(
                        filled ? PlayerSymbol.heartFilled : PlayerSymbol.heart,
                        size: 19,
                        color: filled ? pal.accent : pal.iconMuted,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );

    if (!showBottomDivider) return rowBody;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        rowBody,
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12),
          child: Container(height: 0.8, color: pal.hairline),
        ),
      ],
    );
  }

  Widget _tab({
    required MorandiPalette pal,
    required Key key,
    required String label,
    required bool selected,
    required VoidCallback onTap,
  }) {
    return Expanded(
      child: InkWell(
        key: key,
        onTap: () {
          HapticFeedback.selectionClick();
          onTap();
        },
        child: Container(
          constraints: const BoxConstraints(minHeight: 46),
          alignment: Alignment.center,
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
          decoration: BoxDecoration(
            border: Border(
              bottom: BorderSide(
                color: selected ? pal.accent : pal.hairline,
                width: selected ? 1.8 : 0.8,
              ),
            ),
          ),
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              color: selected ? pal.ink : pal.iconMuted,
              fontSize: 13.5,
              fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
            ),
          ),
        ),
      ),
    );
  }

  static ({Set<String> ids, Set<String> canonicalIds}) _favoriteIdentitySets(
    List<MusicFavorite> favorites,
  ) {
    final ids = <String>{};
    final canonicalIds = <String>{};
    for (final fav in favorites) {
      if (fav.id.isNotEmpty) ids.add(fav.id);
      canonicalIds.add(fav.toCatalogTrack(fallbackIsVocal: false).canonicalId);
    }
    return (ids: ids, canonicalIds: canonicalIds);
  }

  static List<MusicCachedTrack> _uniqueRecentTracks(
    List<MusicFavorite> favorites,
    List<MusicCachedTrack> recentTracks, {
    String? lyricId,
  }) {
    // Match EndlessRadioScheduler.buildUnifiedCatalog: favorite-first dedupe
    // by both storage ID and canonical ID (falling back to presetId+seed+lyricId).
    final favKeys = _favoriteIdentitySets(favorites);
    final seenIds = <String>{...favKeys.ids};
    final seenCanonical = <String>{...favKeys.canonicalIds};
    final unique = <MusicCachedTrack>[];
    for (final track in recentTracks) {
      if (lyricId != null && track.lyricId != lyricId) continue;
      final canon = track.toCatalogTrack().canonicalId;
      if ((track.id.isNotEmpty && seenIds.contains(track.id)) ||
          seenCanonical.contains(canon)) {
        continue;
      }
      if (track.id.isNotEmpty) seenIds.add(track.id);
      seenCanonical.add(canon);
      unique.add(track);
    }
    return unique;
  }

  static List<MusicCachedTrack> _uniqueRecentTracksForLyric(
    String lyricId,
    List<MusicFavorite> favorites,
    List<MusicCachedTrack> recentTracks,
  ) => _uniqueRecentTracks(favorites, recentTracks, lyricId: lyricId);

  Widget _buildSongs(
    AppStrings s,
    MorandiPalette pal,
    List<MusicFavorite> favorites,
    List<LyricDraft> lyrics,
    List<FmStation> stations,
    String? activeFavId,
    MusicPlaybackState favState,
  ) {
    final filter = _lyricFor(_lyricFilterId, lyrics);
    if (_lyricFilterId != null && filter == null) {
      _clearDeletedFilterIfNeeded(_lyricFilterId);
    }
    final visible = filter == null
        ? favorites
        : favorites.where((f) => f.lyricId == filter.id).toList(growable: false);
    final filteredRecent = filter == null
        ? const <MusicCachedTrack>[]
        : _uniqueRecentTracksForLyric(
            filter.id,
            favorites,
            _effectiveRecentTracks,
          );
    final defaultRecent = filter != null
        ? const <MusicCachedTrack>[]
        : _uniqueRecentTracks(favorites, _effectiveRecentTracks);

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (filter != null)
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    _playlistModeEnabled
                        ? cleanPlaylistDisplayTitle(filter.title)
                        : s.radioLyricOriginTag(filter.title),
                    key: const Key('radio_songs_filter_label'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: pal.accent,
                      fontSize: 12.5,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
                TextButton(
                  key: const Key('radio_songs_clear_filter_btn'),
                  onPressed: () => setState(() => _lyricFilterId = null),
                  child: Text(
                    s.radioShowAllSongs,
                    style: TextStyle(color: pal.iconMuted, fontSize: 12),
                  ),
                ),
              ],
            ),
          ),
        if (visible.isEmpty && filteredRecent.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 12),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                PlayerIcon(
                  PlayerSymbol.heart,
                  size: 26,
                  color: pal.iconMuted.withValues(alpha: 0.65),
                ),
                const SizedBox(height: 12),
                Text(
                  s.radioSongsEmptyTitle,
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 15,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  s.radioSongsEmptyHint,
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: pal.iconMuted,
                    fontSize: 13,
                    height: 1.45,
                  ),
                ),
              ],
            ),
          )
        else
          for (final fav in visible)
            _songRow(s, pal, fav, lyrics, stations, activeFavId, favState),
        if (filter != null && filteredRecent.isNotEmpty) ...[
          if (visible.isNotEmpty) ...[
            const SizedBox(height: 12),
            BraunSectionLabel(
              palette: pal,
              label: s.radioRecentCacheEntry(filteredRecent.length),
            ),
          ],
          for (final cached in filteredRecent)
            _recentTrackRow(s, pal, cached, lyrics, stations),
        ],
        if (filter == null && defaultRecent.isNotEmpty) ...[
          const SizedBox(height: 12),
          KeyedSubtree(
            key: const Key('radio_recent_cache_toggle'),
            child: BraunEtchedRow(
              palette: pal,
              showTopBorder: true,
              title: s.radioRecentCacheEntry(defaultRecent.length),
              trailingText: _recentExpanded ? '−' : null,
              showChevron: !_recentExpanded,
              onTap: () {
                HapticFeedback.selectionClick();
                setState(() => _recentExpanded = !_recentExpanded);
              },
            ),
          ),
          if (_recentExpanded)
            for (final cached in defaultRecent)
              _recentTrackRow(s, pal, cached, lyrics, stations),
        ],
      ],
    );
  }

  Widget _recentTrackRow(
    AppStrings s,
    MorandiPalette pal,
    MusicCachedTrack track,
    List<LyricDraft> lyrics,
    List<FmStation> stations,
  ) {
    final st = _stationFor(track.presetId, stations);
    final origin = _lyricFor(track.lyricId, lyrics);
    final sanitized = _playlistModeEnabled
        ? cleanPlaylistDisplayTitle(track.title)
        : sanitizeFavoriteTitle(track.title);
    final stationLabel = st == null
        ? null
        : (_playlistModeEnabled
              ? cleanPlaylistDisplayTitle(st.displayName(s))
              : st.displayName(s));
    final title = sanitized.isNotEmpty
        ? sanitized
        : ((stationLabel != null && stationLabel.isNotEmpty)
              ? stationLabel
              : track.formattedDuration);
    final createdAtLabel = formatRadioCreatedAt(track.createdAtMs);
    final meta = _playlistModeEnabled
        ? [
            if (st != null)
              'FM ${st.formattedFrequency}'
            else if (track.bpm != null && track.bpm! > 0)
              '${track.bpm} BPM',
            track.formattedDuration,
            if (createdAtLabel.isNotEmpty) createdAtLabel,
          ].join(' · ')
        : [
            if (st != null) 'FM ${st.formattedFrequency}',
            if (track.bpm != null && track.bpm! > 0) '${track.bpm} BPM',
            track.formattedDuration,
            if (createdAtLabel.isNotEmpty) createdAtLabel,
          ].join(' · ');

    final Widget recentRowTapTarget = _playlistModeEnabled
        ? _compactTrackTapTarget(
            pal: pal,
            key: Key('radio_recent_play_${track.id}'),
            leading: Icon(
              Icons.play_arrow_rounded,
              size: 20,
              color: pal.iconMuted,
            ),
            title: title,
            subtitle: meta,
            subtitleKey: Key('radio_recent_meta_${track.id}'),
            onTap: widget.onPlayCachedTrack == null
                ? null
                : () {
                    HapticFeedback.selectionClick();
                    widget.onPlayCachedTrack!(track.id);
                  },
          )
        : KeyedSubtree(
            key: Key('radio_recent_play_${track.id}'),
            child: BraunEtchedRow(
              palette: pal,
              leading: Icon(
                Icons.play_arrow_rounded,
                size: 20,
                color: pal.iconMuted,
              ),
              title: title,
              subtitle: meta,
              showBottomBorder: false,
              contentPadding: const EdgeInsets.symmetric(vertical: 10),
              onTap: widget.onPlayCachedTrack == null
                  ? null
                  : () {
                      HapticFeedback.selectionClick();
                      widget.onPlayCachedTrack!(track.id);
                    },
            ),
          );

    return Container(
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: pal.hairline, width: 0.8)),
      ),
      child: Row(
        children: [
          Expanded(child: recentRowTapTarget),
          if (origin != null)
            IconButton(
              key: Key('radio_recent_pin_${track.id}'),
              tooltip: s.radioPinLyricResingTooltip,
              padding: EdgeInsets.zero,
              style: _playlistModeEnabled
                  ? const ButtonStyle(
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    )
                  : null,
              onPressed: () {
                HapticFeedback.selectionClick();
                widget.onSelectLyric(origin);
              },
              constraints: const BoxConstraints.tightFor(width: 40, height: 48),
              icon: PlayerIcon(
                PlayerSymbol.pin,
                size: 17,
                color: pal.iconMuted,
              ),
            ),
          if (widget.onPromoteCachedToFavorite != null)
            IconButton(
              key: Key('radio_recent_promote_${track.id}'),
              tooltip: s.radioPromoteFavoriteTooltip,
              padding: EdgeInsets.zero,
              style: _playlistModeEnabled
                  ? const ButtonStyle(
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    )
                  : null,
              onPressed: () async {
                final liveFavKeys = _favoriteIdentitySets(_effectiveFavorites);
                if ((track.id.isNotEmpty && liveFavKeys.ids.contains(track.id)) ||
                    liveFavKeys.canonicalIds.contains(
                      track.toCatalogTrack().canonicalId,
                    )) {
                  return;
                }
                HapticFeedback.heavyImpact();
                final ok = await widget.onPromoteCachedToFavorite!(track.id);
                if (!ok && mounted) {
                  setState(() => _actionError = s.radioStudioSaveFailed);
                }
              },
              constraints: const BoxConstraints.tightFor(width: 40, height: 48),
              icon: PlayerIcon(
                PlayerSymbol.heart,
                size: 18,
                color: pal.iconMuted,
              ),
            ),
        ],
      ),
    );
  }

  Widget _compactTrackTapTarget({
    required MorandiPalette pal,
    required Key key,
    required Widget leading,
    required String title,
    required String subtitle,
    Key? subtitleKey,
    String? inlineBadge,
    bool boldTitle = false,
    required VoidCallback? onTap,
  }) {
    return Semantics(
      container: true,
      button: onTap != null,
      enabled: onTap != null,
      child: FocusableActionDetector(
        enabled: onTap != null,
        actions: onTap == null
            ? null
            : <Type, Action<Intent>>{
                ActivateIntent: CallbackAction<ActivateIntent>(
                  onInvoke: (_) {
                    onTap();
                    return null;
                  },
                ),
              },
        child: GestureDetector(
          key: key,
          behavior: HitTestBehavior.opaque,
          onTap: onTap,
          child: ConstrainedBox(
            constraints: const BoxConstraints(minHeight: 54),
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: 10),
              child: Row(
                children: [
                  SizedBox(width: 24, child: Center(child: leading)),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Wrap(
                          spacing: 6,
                          runSpacing: 2,
                          crossAxisAlignment: WrapCrossAlignment.center,
                          children: [
                            Text(
                              title,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                color: pal.ink,
                                fontSize: 14.5,
                                fontWeight: boldTitle
                                    ? FontWeight.w700
                                    : FontWeight.w500,
                                height: 1.25,
                              ),
                            ),
                            if (inlineBadge != null && inlineBadge.isNotEmpty)
                              Text(
                                inlineBadge,
                                style: TextStyle(
                                  color: pal.accent,
                                  fontSize: 11.5,
                                  fontWeight: FontWeight.w600,
                                  height: 1.2,
                                ),
                              ),
                          ],
                        ),
                        if (subtitle.isNotEmpty) ...[
                          const SizedBox(height: 2),
                          Text(
                            subtitle,
                            key: subtitleKey,
                            style: TextStyle(
                              color: pal.iconMuted,
                              fontSize: 12,
                              fontWeight: FontWeight.w400,
                              fontFeatures: kTabularNums,
                              height: 1.25,
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _songRow(
    AppStrings s,
    MorandiPalette pal,
    MusicFavorite fav,
    List<LyricDraft> lyrics,
    List<FmStation> stations,
    String? activeFavId,
    MusicPlaybackState favState,
  ) {
    final st = _stationFor(fav.presetId, stations);
    final origin = _lyricFor(fav.lyricId, lyrics);
    final sanitized = _playlistModeEnabled
        ? cleanPlaylistDisplayTitle(fav.title)
        : sanitizeFavoriteTitle(fav.title);
    final cleanStationName = st == null
        ? ''
        : (_playlistModeEnabled
              ? cleanPlaylistDisplayTitle(st.displayName(s))
              : st.displayName(s));
    final cleanOriginTitle = origin == null
        ? ''
        : (_playlistModeEnabled
              ? cleanPlaylistDisplayTitle(origin.title)
              : origin.title);
    final title = sanitized.isNotEmpty
        ? sanitized
        : (cleanStationName.isNotEmpty
              ? cleanStationName
              : (cleanOriginTitle.isNotEmpty ? cleanOriginTitle : null) ??
                    fav.formattedDuration);
    final createdAtLabel = formatRadioCreatedAt(
      resolveFavoriteCreatedAtMs(fav, _effectiveRecentTracks),
    );
    final metaParts = _playlistModeEnabled
        ? <String>[
            if (st != null)
              'FM ${st.formattedFrequency}'
            else if (fav.bpm != null && fav.bpm! > 0)
              '${fav.bpm} BPM',
            fav.formattedDuration,
            if (createdAtLabel.isNotEmpty) createdAtLabel,
          ]
        : <String>[
            if (origin != null)
              s.radioLyricOriginTag(origin.title)
            else if (cleanStationName.isNotEmpty)
              cleanStationName,
            if (st != null)
              'FM ${st.formattedFrequency}'
            else if (fav.bpm != null && fav.bpm! > 0)
              '${fav.bpm} BPM',
            fav.formattedDuration,
            if (createdAtLabel.isNotEmpty) createdAtLabel,
          ];
    final meta = metaParts.join(' · ');
    final active = fav.id == activeFavId;
    final playing = active && favState == MusicPlaybackState.playing;
    final Widget songLeading = playing
        ? Icon(
            Icons.pause_rounded,
            size: _playlistModeEnabled ? 20 : 21,
            color: pal.accent,
          )
        : _playlistModeEnabled
        ? Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              color: active
                  ? pal.accent
                  : st == null
                  ? pal.iconMuted
                  : (st.palette.isLight == pal.isLight
                        ? st.palette.accent
                        : st.palette.surfaceTop),
              shape: BoxShape.circle,
            ),
          )
        : Icon(
            Icons.play_arrow_rounded,
            size: 21,
            color: active ? pal.accent : pal.ink,
          );

    void handleSongTap() {
      HapticFeedback.selectionClick();
      if (!_isLive) {
        setState(() {
          if (_activeFavId == fav.id) {
            _favState = _favState == MusicPlaybackState.playing
                ? MusicPlaybackState.paused
                : MusicPlaybackState.playing;
          } else {
            _activeFavId = fav.id;
            _favState = MusicPlaybackState.playing;
          }
        });
      }
      widget.onPlayFavorite(fav.id);
    }

    final Widget songTapTarget = _playlistModeEnabled
        ? _compactTrackTapTarget(
            pal: pal,
            key: Key('radio_fav_play_${fav.id}'),
            leading: songLeading,
            title: title,
            subtitle: meta,
            subtitleKey: Key('radio_fav_meta_${fav.id}'),
            inlineBadge: playing ? s.radioPlayingTag : null,
            boldTitle: playing,
            onTap: handleSongTap,
          )
        : KeyedSubtree(
            key: Key('radio_fav_play_${fav.id}'),
            child: BraunEtchedRow(
              palette: pal,
              leading: songLeading,
              title: title,
              subtitle: meta,
              trailingText: playing ? s.radioPlayingTag : null,
              isActiveState: playing,
              showBottomBorder: false,
              contentPadding: const EdgeInsets.symmetric(vertical: 10),
              onTap: handleSongTap,
            ),
          );

    return Container(
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: pal.hairline, width: 0.8)),
      ),
      child: Row(
        children: [
          Expanded(child: songTapTarget),
          if (origin != null)
            IconButton(
              key: Key('radio_fav_pin_${fav.id}'),
              tooltip: s.radioPinLyricResingTooltip,
              padding: EdgeInsets.zero,
              style: _playlistModeEnabled
                  ? const ButtonStyle(
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    )
                  : null,
              onPressed: () {
                HapticFeedback.selectionClick();
                widget.onSelectLyric(origin);
              },
              constraints: const BoxConstraints.tightFor(width: 40, height: 48),
              icon: PlayerIcon(
                PlayerSymbol.pin,
                size: 17,
                color: pal.iconMuted,
              ),
            ),
          if (widget.onShareFavorite != null)
            IconButton(
              key: Key('radio_fav_share_${fav.id}'),
              tooltip: s.radioSharePosterTooltip,
              padding: EdgeInsets.zero,
              style: _playlistModeEnabled
                  ? const ButtonStyle(
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    )
                  : null,
              onPressed: () {
                HapticFeedback.selectionClick();
                widget.onShareFavorite!(fav);
              },
              constraints: const BoxConstraints.tightFor(width: 40, height: 48),
              icon: PlayerIcon(
                PlayerSymbol.share,
                size: 18,
                color: pal.iconMuted,
              ),
            ),
          IconButton(
            key: Key('radio_fav_delete_${fav.id}'),
            tooltip: s.radioDeleteFavoriteTooltip,
            padding: EdgeInsets.zero,
            style: _playlistModeEnabled
                ? const ButtonStyle(
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  )
                : null,
            onPressed: () => _deleteFavorite(fav.id),
            constraints: const BoxConstraints.tightFor(width: 40, height: 48),
            icon: PlayerIcon(
              PlayerSymbol.trash,
              size: 18,
              color: pal.iconMuted,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLyrics(
    AppStrings s,
    MorandiPalette pal,
    List<MusicFavorite> favorites,
    List<MusicCachedTrack> recentTracks,
    List<LyricDraft> lyrics, {
    required bool showInlineSwitch,
  }) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (lyrics.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 12),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  s.radioLyricsEmptyTitle,
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 15,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  s.radioLyricsEmptyHint,
                  textAlign: TextAlign.center,
                  style: TextStyle(color: pal.iconMuted, fontSize: 13),
                ),
              ],
            ),
          )
        else
          for (final draft in lyrics)
            _lyricRow(s, pal, draft, favorites, recentTracks),
        if (showInlineSwitch) ...[
          const SizedBox(height: 12),
          Center(
            child: InkWell(
              key: const Key('radio_switch_instrumental_btn'),
              borderRadius: BorderRadius.circular(8),
              onTap: () {
                HapticFeedback.selectionClick();
                widget.onSwitchToInstrumental();
              },
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                child: Text(
                  '${s.radioBackToInstrumental} ›',
                  style: TextStyle(
                    color: pal.iconMuted,
                    fontSize: 13,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _lyricRow(
    AppStrings s,
    MorandiPalette pal,
    LyricDraft draft,
    List<MusicFavorite> favorites,
    List<MusicCachedTrack> recentTracks,
  ) {
    final favCount = favorites.where((f) => f.lyricId == draft.id).length;
    final uniqueRecent = _uniqueRecentTracksForLyric(
      draft.id,
      favorites,
      recentTracks,
    );
    final count = favCount + uniqueRecent.length;
    final isDraft = !draft.isBuiltIn && !draft.inRadioPool;
    final baseSub = draft.previewLine.isNotEmpty
        ? draft.previewLine
        : (draft.isBuiltIn ? s.radioLyricBuiltinHint : '');
    final sub = (isDraft && count > 0)
        ? (baseSub.isNotEmpty
              ? '${s.radioLyricDraftTag} · $baseSub'
              : s.radioLyricDraftTag)
        : baseSub;

    return Container(
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: pal.hairline, width: 0.8)),
      ),
      child: Row(
        children: [
          Expanded(
            child: KeyedSubtree(
              key: Key('radio_lyric_${draft.id}'),
              child: BraunEtchedRow(
                palette: pal,
                title: draft.title,
                subtitle: sub.isNotEmpty ? sub : null,
                trailingText: count == 0
                    ? (isDraft
                          ? s.radioLyricDraftTag
                          : (draft.isBuiltIn ? null : s.radioLyricNoSongsYet))
                    : null,
                trailingKey: count == 0 && isDraft
                    ? Key('radio_lyric_draft_${draft.id}')
                    : null,
                showChevron: count == 0 && (isDraft || draft.isBuiltIn),
                showBottomBorder: false,
                contentPadding: const EdgeInsets.symmetric(vertical: 10),
                onTap: () {
                  HapticFeedback.selectionClick();
                  if (isDraft && widget.onEditDraft != null) {
                    widget.onEditDraft!(draft);
                  } else {
                    widget.onSelectLyric(draft);
                  }
                },
              ),
            ),
          ),
          if (count > 0)
            InkWell(
              key: Key('radio_lyric_count_${draft.id}'),
              onTap: () => setState(() {
                _viewEpoch++;
                _actionError = null;
                _lyricFilterId = draft.id;
                _tabIndex = 0;
                _view = RadioLibrarySheetView.favorites;
              }),
              borderRadius: BorderRadius.circular(8),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 12),
                child: Text(
                  '${s.radioLyricSongCount(count)} ›',
                  style: TextStyle(
                    color: pal.iconMuted,
                    fontSize: 12,
                    fontWeight: FontWeight.w500,
                    fontFeatures: kTabularNums,
                  ),
                ),
              ),
            ),
          if (!draft.isBuiltIn && widget.onDeleteLyric != null)
            IconButton(
              key: Key('radio_lyric_delete_${draft.id}'),
              tooltip: s.radioDeleteLyricTooltip,
              padding: EdgeInsets.zero,
              onPressed: () => _deleteLyric(draft.id),
              constraints: const BoxConstraints.tightFor(width: 40, height: 48),
              icon: PlayerIcon(
                PlayerSymbol.trash,
                size: 17,
                color: pal.iconMuted,
              ),
            ),
        ],
      ),
    );
  }
}
