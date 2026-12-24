import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../studio/braun_tactile_controls.dart';
import '../studio/fm_station_store.dart';
import '../studio/lyrics_notebook.dart';
import '../player/music_radio_models.dart';

/// Pure v4 hairline Archive drawer split cleanly into **Songs** | **Lyrics**.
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

  List<MusicCachedTrack> get _effectiveRecentTracks =>
      _isLive ? (widget.liveRecentTracks?.call() ?? widget.recentTracks) : widget.recentTracks;

  List<LyricDraft> get _effectiveLyrics => _isLive
      ? (widget.liveLyrics?.call() ?? widget.stationStore?.allLyrics ?? widget.lyrics)
      : _lyrics;

  List<FmStation> get _effectiveStations => _isLive
      ? (widget.liveStations?.call() ?? widget.stationStore?.stations ?? widget.stations)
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
        setState(() => _actionError = AppStrings.of(context).radioStudioSaveFailed);
      }
      return;
    }
    if (!mounted) return;
    setState(() {
      _actionError = null;
      if (!_isLive) {
        _favorites = _favorites.where((f) => f.id != id).toList(growable: false);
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
        setState(() => _actionError = AppStrings.of(context).radioStudioSaveFailed);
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
    final hairline = braunHairline(0.12);
    final favorites = _effectiveFavorites;
    final lyrics = _effectiveLyrics;
    final stations = _effectiveStations;
    final activeFavId = _effectiveActiveFavId;
    final favState = _effectiveFavState;

    return SheetContainer(
      key: const Key('radio_library_sheet'),
      tint: pal.surfaceFlat,
      title: s.radioLibraryArchiveTitle,
      action: _tabIndex == 1 && widget.onCreateLyric != null
          ? IconButton(
              key: const Key('radio_lyrics_add_btn'),
              tooltip: s.radioWriteLyricsEntry,
              onPressed: widget.onCreateLyric,
              constraints: const BoxConstraints.tightFor(width: 48, height: 48),
              icon: const Icon(Icons.add_rounded, color: sheetInk, size: 22),
            )
          : (_tabIndex == 0 && widget.onImportPoster != null
                ? IconButton(
                    key: const Key('radio_library_import_poster_btn'),
                    tooltip: s.radioImportPosterTooltip,
                    onPressed: () {
                      HapticFeedback.selectionClick();
                      widget.onImportPoster?.call();
                    },
                    constraints: const BoxConstraints.tightFor(width: 48, height: 48),
                    icon: PlayerIcon(
                      PlayerSymbol.importPoster,
                      size: 20,
                      color: sheetInk.withValues(alpha: 0.9),
                    ),
                  )
                : Text('48 kHz WAV', style: TextStyle(color: sheetMuted.withValues(alpha: 0.72), fontSize: 11.5, fontFeatures: kTabularNums))),
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                _tab(key: const Key('radio_tab_favorites'), label: '${s.radioTabSongs} (${favorites.length})', selected: _tabIndex == 0, accent: pal.accent, onTap: () => setState(() => _tabIndex = 0)),
                _tab(key: const Key('radio_tab_lyrics'), label: '${s.radioTabLyrics} (${lyrics.length})', selected: _tabIndex == 1, accent: pal.accent, onTap: () => setState(() => _tabIndex = 1)),
              ],
            ),
            const SizedBox(height: 10),
            if (_actionError != null) ...[
              Text(
                _actionError!,
                key: const Key('radio_library_action_error'),
                style: const TextStyle(color: Color(0xFFF3B6A5), fontSize: 12),
              ),
              const SizedBox(height: 8),
            ],
            if (_tabIndex == 0)
              _buildSongs(s, pal, hairline, favorites, lyrics, stations, activeFavId, favState)
            else
              _buildLyrics(s, pal, hairline, favorites, lyrics),
          ],
        ),
      ),
    );
  }

  Widget _tab({required Key key, required String label, required bool selected, required Color accent, required VoidCallback onTap}) {
    return Expanded(
      child: InkWell(
        key: key,
        onTap: () {
          HapticFeedback.selectionClick();
          onTap();
        },
        child: Container(
          constraints: const BoxConstraints(minHeight: 48),
          alignment: Alignment.center,
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
          decoration: BoxDecoration(
            border: Border(bottom: BorderSide(color: selected ? accent : braunHairline(0.12), width: selected ? 1.8 : 0.8)),
          ),
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(color: selected ? sheetInk : sheetMuted, fontSize: 13.5, fontWeight: selected ? FontWeight.w600 : FontWeight.w400),
          ),
        ),
      ),
    );
  }

  Widget _buildSongs(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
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
                    style: TextStyle(color: pal.accent, fontSize: 12.5, fontWeight: FontWeight.w500),
                  ),
                ),
                TextButton(
                  key: const Key('radio_songs_clear_filter_btn'),
                  onPressed: () => setState(() => _lyricFilterId = null),
                  child: Text(s.radioShowAllSongs, style: const TextStyle(color: sheetMuted, fontSize: 12)),
                ),
              ],
            ),
          ),
        if (visible.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 12),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                PlayerIcon(PlayerSymbol.heart, size: 28, color: sheetMuted.withValues(alpha: 0.55)),
                const SizedBox(height: 12),
                Text(s.radioSongsEmptyTitle, textAlign: TextAlign.center, style: const TextStyle(color: sheetInk, fontSize: 15, fontWeight: FontWeight.w500)),
                const SizedBox(height: 6),
                Text(s.radioSongsEmptyHint, textAlign: TextAlign.center, style: const TextStyle(color: sheetMuted, fontSize: 13, height: 1.45)),
              ],
            ),
          )
        else
          for (int i = 0; i < visible.length; i++) ...[
            if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
            _songRow(s, pal, visible[i], lyrics, stations, activeFavId, favState),
          ],
        if (filter == null && _effectiveRecentTracks.isNotEmpty) ...[
          const SizedBox(height: 14),
          Divider(height: 1, thickness: 0.8, color: hairline),
          InkWell(
            key: const Key('radio_recent_cache_toggle'),
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _recentExpanded = !_recentExpanded);
            },
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 48),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
                child: Row(
                  children: [
                    Expanded(
                      child: Text(
                        s.radioRecentCacheEntry(_effectiveRecentTracks.length),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(color: sheetMuted.withValues(alpha: 0.88), fontSize: 12.5),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Icon(
                      _recentExpanded ? Icons.keyboard_arrow_down_rounded : Icons.chevron_right_rounded,
                      size: 18,
                      color: sheetMuted.withValues(alpha: 0.78),
                    ),
                  ],
                ),
              ),
            ),
          ),
          if (_recentExpanded)
            for (final cached in _effectiveRecentTracks) ...[
              Divider(height: 1, thickness: 0.6, color: hairline),
              _recentTrackRow(s, pal, cached, stations),
            ],
        ],
      ],
    );
  }

  Widget _recentTrackRow(
    AppStrings s,
    MorandiPalette pal,
    MusicCachedTrack track,
    List<FmStation> stations,
  ) {
    final st = _stationFor(track.presetId, stations);
    final sanitized = sanitizeFavoriteTitle(track.title);
    final title = sanitized.isNotEmpty ? sanitized : (st?.displayName(s) ?? track.formattedDuration);
    final meta = [
      if (st != null) 'FM ${st.formattedFrequency}',
      if (track.bpm != null && track.bpm! > 0) '${track.bpm} BPM',
      track.formattedDuration,
    ].join(' · ');
    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('radio_recent_play_${track.id}'),
            onTap: widget.onPlayCachedTrack == null
                ? null
                : () {
                    HapticFeedback.selectionClick();
                    widget.onPlayCachedTrack!(track.id);
                  },
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 50),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 8),
                child: Row(
                  children: [
                    Icon(Icons.play_arrow_rounded, size: 20, color: sheetMuted.withValues(alpha: 0.9)),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(title, maxLines: 1, overflow: TextOverflow.ellipsis, style: TextStyle(color: sheetInk.withValues(alpha: 0.88), fontSize: 13.5)),
                          Text(meta, maxLines: 1, overflow: TextOverflow.ellipsis, style: TextStyle(color: sheetMuted.withValues(alpha: 0.78), fontSize: 11.5, fontFeatures: kTabularNums)),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
        if (widget.onPromoteCachedToFavorite != null)
          IconButton(
            key: Key('radio_recent_promote_${track.id}'),
            tooltip: s.radioPromoteFavoriteTooltip,
            onPressed: () async {
              HapticFeedback.heavyImpact();
              final ok = await widget.onPromoteCachedToFavorite!(track.id);
              if (!ok && mounted) {
                setState(() => _actionError = s.radioStudioSaveFailed);
              }
            },
            constraints: const BoxConstraints.tightFor(width: 48, height: 48),
            icon: PlayerIcon(PlayerSymbol.heart, size: 18, color: pal.accent),
          ),
      ],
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
    // Never falsely label deleted custom stations as FM 88.4 or unlinked clips as Instrumental.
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

    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('radio_fav_play_${fav.id}'),
            onTap: () {
              HapticFeedback.selectionClick();
              if (!_isLive) {
                setState(() {
                  if (_activeFavId == fav.id) {
                    _favState = _favState == MusicPlaybackState.playing ? MusicPlaybackState.paused : MusicPlaybackState.playing;
                  } else {
                    _activeFavId = fav.id;
                    _favState = MusicPlaybackState.playing;
                  }
                });
              }
              widget.onPlayFavorite(fav.id);
            },
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 54),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
                child: Row(
                  children: [
                    Icon(playing ? Icons.pause_rounded : Icons.play_arrow_rounded, size: 22, color: active ? pal.accent : sheetInk),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(title, maxLines: 1, overflow: TextOverflow.ellipsis, style: TextStyle(color: active ? pal.accent : sheetInk, fontSize: 14.5, fontWeight: FontWeight.w500)),
                          Text(meta, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(color: sheetMuted, fontSize: 12, fontFeatures: kTabularNums)),
                        ],
                      ),
                    ),
                    if (playing) ...[
                      const SizedBox(width: 8),
                      Text(s.radioPlayingTag, style: TextStyle(color: pal.accent, fontSize: 11.5, fontWeight: FontWeight.w500)),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ),
        if (widget.onShareFavorite != null)
          IconButton(
            key: Key('radio_fav_share_${fav.id}'),
            tooltip: s.radioSharePosterTooltip,
            onPressed: () {
              HapticFeedback.selectionClick();
              widget.onShareFavorite!(fav);
            },
            constraints: const BoxConstraints.tightFor(width: 44, height: 48),
            icon: PlayerIcon(
              PlayerSymbol.share,
              size: 18,
              color: sheetMuted.withValues(alpha: 0.85),
            ),
          ),
        IconButton(
          key: Key('radio_fav_delete_${fav.id}'),
          tooltip: s.radioDeleteFavoriteTooltip,
          onPressed: () => _deleteFavorite(fav.id),
          constraints: const BoxConstraints.tightFor(width: 48, height: 48),
          icon: PlayerIcon(PlayerSymbol.trash, size: 18, color: sheetMuted.withValues(alpha: 0.85)),
        ),
      ],
    );
  }

  Widget _buildLyrics(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
    List<MusicFavorite> favorites,
    List<LyricDraft> lyrics,
  ) {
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
                Text(s.radioLyricsEmptyTitle, textAlign: TextAlign.center, style: const TextStyle(color: sheetInk, fontSize: 15, fontWeight: FontWeight.w500)),
                const SizedBox(height: 6),
                Text(s.radioLyricsEmptyHint, textAlign: TextAlign.center, style: const TextStyle(color: sheetMuted, fontSize: 13)),
              ],
            ),
          )
        else
          for (int i = 0; i < lyrics.length; i++) ...[
            if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
            _lyricRow(s, pal, lyrics[i], favorites),
          ],
        const SizedBox(height: 12),
        Divider(height: 1, thickness: 0.8, color: hairline),
        InkWell(
          key: const Key('radio_switch_instrumental_btn'),
          onTap: () {
            HapticFeedback.selectionClick();
            widget.onSwitchToInstrumental();
          },
          child: ConstrainedBox(
            constraints: const BoxConstraints(minHeight: 48),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
              child: Row(
                children: [
                  Expanded(child: Text(s.radioBackToInstrumental, maxLines: 1, overflow: TextOverflow.ellipsis, style: TextStyle(color: sheetMuted.withValues(alpha: 0.9), fontSize: 12.5))),
                  const SizedBox(width: 8),
                  Text(s.radioSwitchAction, style: TextStyle(color: pal.accent, fontSize: 13, fontWeight: FontWeight.w500)),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _lyricRow(AppStrings s, MorandiPalette pal, LyricDraft draft, List<MusicFavorite> favorites) {
    final count = favorites.where((f) => f.lyricId == draft.id).length;
    final sub = draft.previewLine.isNotEmpty ? draft.previewLine : (draft.isBuiltIn ? s.radioLyricBuiltinHint : '');
    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('radio_lyric_${draft.id}'),
            onTap: () {
              HapticFeedback.selectionClick();
              widget.onSelectLyric(draft);
            },
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 54),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(draft.title, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(color: sheetInk, fontSize: 14.5, fontWeight: FontWeight.w500)),
                    if (sub.isNotEmpty) Text(sub, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(color: sheetMuted, fontSize: 12)),
                  ],
                ),
              ),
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
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 12),
              child: Text('${s.radioLyricSongCount(count)} ›', style: TextStyle(color: pal.accent, fontSize: 12, fontWeight: FontWeight.w500, fontFeatures: kTabularNums)),
            ),
          )
        else
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 8),
            child: Text(draft.isBuiltIn ? '›' : s.radioLyricNoSongsYet, style: TextStyle(color: sheetMuted.withValues(alpha: 0.72), fontSize: 12)),
          ),
        if (!draft.isBuiltIn && widget.onDeleteLyric != null)
          IconButton(
            key: Key('radio_lyric_delete_${draft.id}'),
            tooltip: s.radioDeleteFavoriteTooltip,
            onPressed: () => _deleteLyric(draft.id),
            constraints: const BoxConstraints.tightFor(width: 44, height: 48),
            icon: PlayerIcon(PlayerSymbol.trash, size: 17, color: sheetMuted.withValues(alpha: 0.7)),
          ),
      ],
    );
  }
}
