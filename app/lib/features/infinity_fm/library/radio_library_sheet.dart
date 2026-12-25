import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';
import '../studio/braun_tactile_controls.dart';
import '../studio/fm_station_store.dart';
import '../studio/lyrics_notebook.dart';

/// Unified Archive drawer (`21/22 收藏双页`) split into **Songs** | **Lyrics**.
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
  late int _tabIndex;
  late List<MusicFavorite> _favorites;
  late List<LyricDraft> _lyrics;
  late String? _activeFavId;
  late MusicPlaybackState _favState;
  late String? _lyricFilterId;
  bool _recentExpanded = false;
  String? _actionError;

  bool get _isLive => widget.listenable != null;

  @override
  void initState() {
    super.initState();
    _tabIndex = widget.initialTab.clamp(0, 1);
    _favorites = List<MusicFavorite>.of(widget.favorites);
    _lyrics = List<LyricDraft>.of(widget.lyrics);
    _activeFavId = widget.playingFavoriteId;
    _favState = widget.playbackState;
    _lyricFilterId = widget.initialLyricFilterId;
  }

  List<MusicFavorite> get _effectiveFavorites =>
      _isLive ? (widget.liveFavorites?.call() ?? widget.favorites) : _favorites;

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
      if (!_isLive) {
        _favorites = _favorites
            .where((f) => f.id != id)
            .toList(growable: false);
        if (_activeFavId == id) {
          _activeFavId = null;
          _favState = MusicPlaybackState.idle;
        }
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

    final isSongs = _tabIndex == 0;
    final hasLyricCreate = !isSongs && widget.onCreateLyric != null;
    final hasSongImport = isSongs && widget.onImportPoster != null;

    final String? primaryLabel = isSongs
        ? (hasSongImport ? s.radioImportPosterTooltip : null)
        : (hasLyricCreate ? '+ ${s.radioWriteLyricsEntry}' : null);
    final Key? primaryKey = isSongs
        ? (hasSongImport ? const Key('radio_library_import_poster_btn') : null)
        : (hasLyricCreate ? const Key('radio_lyrics_add_btn') : null);
    final VoidCallback? primaryAction = isSongs
        ? (hasSongImport
              ? () {
                  HapticFeedback.selectionClick();
                  widget.onImportPoster?.call();
                }
              : null)
        : widget.onCreateLyric;

    return BraunSheetScaffold(
      key: const Key('radio_library_sheet'),
      palette: pal,
      title: s.radioLibraryArchiveTitle,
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
            Row(
              children: [
                _tab(
                  pal: pal,
                  key: const Key('radio_tab_favorites'),
                  label: '${s.radioTabSongs} (${favorites.length})',
                  selected: isSongs,
                  onTap: () => setState(() => _tabIndex = 0),
                ),
                _tab(
                  pal: pal,
                  key: const Key('radio_tab_lyrics'),
                  label: '${s.radioTabLyrics} (${lyrics.length})',
                  selected: !isSongs,
                  onTap: () => setState(() => _tabIndex = 1),
                ),
              ],
            ),
            const SizedBox(height: 10),
            if (_actionError != null) ...[
              Text(
                _actionError!,
                key: const Key('radio_library_action_error'),
                style: TextStyle(color: danger, fontSize: 12),
              ),
              const SizedBox(height: 8),
            ],
            if (isSongs)
              _buildSongs(s, pal, favorites, lyrics, stations, activeFavId, favState)
            else
              _buildLyrics(
                s,
                pal,
                favorites,
                _effectiveRecentTracks,
                lyrics,
                showInlineSwitch: !hasLyricCreate,
              ),
          ],
        ),
      ),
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
                    s.radioLyricOriginTag(filter.title),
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
    final sanitized = sanitizeFavoriteTitle(track.title);
    final title = sanitized.isNotEmpty
        ? sanitized
        : (st?.displayName(s) ?? track.formattedDuration);
    final meta = [
      if (st != null) 'FM ${st.formattedFrequency}',
      if (track.bpm != null && track.bpm! > 0) '${track.bpm} BPM',
      track.formattedDuration,
    ].join(' · ');

    return Container(
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: pal.hairline, width: 0.8)),
      ),
      child: Row(
        children: [
          Expanded(
            child: KeyedSubtree(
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
            ),
          ),
          if (origin != null)
            IconButton(
              key: Key('radio_recent_pin_${track.id}'),
              tooltip: s.radioPinLyricResingTooltip,
              padding: EdgeInsets.zero,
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
    final sanitized = sanitizeFavoriteTitle(fav.title);
    final title = sanitized.isNotEmpty
        ? sanitized
        : (st?.displayName(s) ?? origin?.title ?? fav.formattedDuration);
    final metaParts = <String>[
      if (origin != null)
        s.radioLyricOriginTag(origin.title)
      else if (st != null)
        st.displayName(s),
      if (st != null)
        'FM ${st.formattedFrequency}'
      else if (fav.bpm != null && fav.bpm! > 0)
        '${fav.bpm} BPM',
      fav.formattedDuration,
    ];
    final meta = metaParts.join(' · ');
    final active = fav.id == activeFavId;
    final playing = active && favState == MusicPlaybackState.playing;

    return Container(
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: pal.hairline, width: 0.8)),
      ),
      child: Row(
        children: [
          Expanded(
            child: KeyedSubtree(
              key: Key('radio_fav_play_${fav.id}'),
              child: BraunEtchedRow(
                palette: pal,
                leading: Icon(
                  playing ? Icons.pause_rounded : Icons.play_arrow_rounded,
                  size: 21,
                  color: active ? pal.accent : pal.ink,
                ),
                title: title,
                subtitle: meta,
                trailingText: playing ? s.radioPlayingTag : null,
                isActiveState: playing,
                showBottomBorder: false,
                contentPadding: const EdgeInsets.symmetric(vertical: 10),
                onTap: () {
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
                },
              ),
            ),
          ),
          if (origin != null)
            IconButton(
              key: Key('radio_fav_pin_${fav.id}'),
              tooltip: s.radioPinLyricResingTooltip,
              padding: EdgeInsets.zero,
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
                _lyricFilterId = draft.id;
                _tabIndex = 0;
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
