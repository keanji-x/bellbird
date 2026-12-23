import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import 'lyrics_notebook.dart';
import 'music_radio_models.dart';

/// Pure v4 hairline Archive drawer split cleanly into two unmixed tabs:
/// - **歌曲** (`Songs`): saved 48 kHz stereo WAV favorites only, showing origin
///   lyric draft lineage (`词《...》 · FM xx.x · 00:28`) and optional drill-in
///   filter by `lyricId`.
/// - **词稿** (`Lyrics`): clean lyric notebook with dynamic `N 首曲 ›` badges
///   expressing `1 lyric → N songs` lineage + lossless switch back to
///   pure instrumental.
Future<void> showRadioStationLibrarySheet({
  required BuildContext context,
  required MorandiPalette palette,
  required List<MusicFavorite> favorites,
  required List<LyricDraft> lyrics,
  List<FmStation> stations = FmStation.defaultStations,
  required String? playingFavoriteId,
  MusicPlaybackState playbackState = MusicPlaybackState.idle,
  required ValueChanged<String> onPlayFavorite,
  required Future<bool> Function(String id) onDeleteFavorite,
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
        lyrics: lyrics,
        stations: stations,
        playingFavoriteId: playingFavoriteId,
        playbackState: playbackState,
        initialTab: initialTab,
        initialLyricFilterId: initialLyricFilterId,
        onPlayFavorite: onPlayFavorite,
        onDeleteFavorite: onDeleteFavorite,
        onSelectLyric: (draft) {
          Navigator.of(ctx).pop();
          onSelectLyric(draft);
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
    required this.lyrics,
    required this.stations,
    required this.playingFavoriteId,
    required this.playbackState,
    required this.initialTab,
    required this.initialLyricFilterId,
    required this.onPlayFavorite,
    required this.onDeleteFavorite,
    required this.onSelectLyric,
    required this.onSwitchToInstrumental,
    this.onCreateLyric,
    this.onDeleteLyric,
  });

  final MorandiPalette palette;
  final List<MusicFavorite> favorites;
  final List<LyricDraft> lyrics;
  final List<FmStation> stations;
  final String? playingFavoriteId;
  final MusicPlaybackState playbackState;
  final int initialTab;
  final String? initialLyricFilterId;
  final ValueChanged<String> onPlayFavorite;
  final Future<bool> Function(String id) onDeleteFavorite;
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
  late MusicPlaybackState _favPlaybackState;
  late String? _lyricFilterId;

  @override
  void initState() {
    super.initState();
    _tabIndex = widget.initialTab.clamp(0, 1);
    _favorites = List<MusicFavorite>.of(widget.favorites);
    _lyrics = List<LyricDraft>.of(widget.lyrics);
    _activeFavId = widget.playingFavoriteId;
    _favPlaybackState = widget.playbackState;
    _lyricFilterId = widget.initialLyricFilterId;
  }

  FmStation _stationFor(String presetId) {
    for (final s in widget.stations) {
      if (s.id == presetId) return s;
    }
    return FmStation.byId(presetId);
  }

  LyricDraft? _lyricFor(String? lyricId) {
    if (lyricId == null || lyricId.isEmpty) return null;
    for (final l in _lyrics) {
      if (l.id == lyricId) return l;
    }
    return null;
  }

  int _songCountForLyric(String lyricId) {
    int count = 0;
    for (final fav in _favorites) {
      if (fav.lyricId == lyricId) count++;
    }
    return count;
  }

  void _handleFavoriteTap(String id) {
    HapticFeedback.selectionClick();
    setState(() {
      if (_activeFavId == id) {
        _favPlaybackState = _favPlaybackState == MusicPlaybackState.playing
            ? MusicPlaybackState.paused
            : MusicPlaybackState.playing;
      } else {
        _activeFavId = id;
        _favPlaybackState = MusicPlaybackState.playing;
      }
    });
    widget.onPlayFavorite(id);
  }

  Future<void> _deleteFavorite(String id) async {
    HapticFeedback.selectionClick();
    final deleted = await widget.onDeleteFavorite(id);
    if (!mounted || !deleted) return;
    setState(() {
      _favorites = _favorites.where((f) => f.id != id).toList(growable: false);
      if (_activeFavId == id) {
        _activeFavId = null;
        _favPlaybackState = MusicPlaybackState.idle;
      }
    });
  }

  Future<void> _deleteLyric(String id) async {
    final cb = widget.onDeleteLyric;
    if (cb == null) return;
    HapticFeedback.selectionClick();
    final deleted = await cb(id);
    if (!mounted || !deleted) return;
    setState(() {
      _lyrics = _lyrics.where((d) => d.id != id).toList(growable: false);
      if (_lyricFilterId == id) _lyricFilterId = null;
    });
  }

  void _drillIntoLyricSongs(String lyricId) {
    HapticFeedback.selectionClick();
    setState(() {
      _lyricFilterId = lyricId;
      _tabIndex = 0;
    });
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = sheetInk.withValues(alpha: 0.12);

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
          : Text(
              '48 kHz WAV',
              style: TextStyle(
                color: sheetMuted.withValues(alpha: 0.72),
                fontSize: 11.5,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Clean dual tab bar: Songs | Lyrics
            Row(
              children: [
                Expanded(
                  child: _TabButton(
                    key: const Key('radio_tab_favorites'),
                    label: '${s.radioTabSongs} (${_favorites.length})',
                    selected: _tabIndex == 0,
                    accent: pal.accent,
                    hairline: hairline,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      setState(() => _tabIndex = 0);
                    },
                  ),
                ),
                Expanded(
                  child: _TabButton(
                    key: const Key('radio_tab_lyrics'),
                    label: '${s.radioTabLyrics} (${_lyrics.length})',
                    selected: _tabIndex == 1,
                    accent: pal.accent,
                    hairline: hairline,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      setState(() => _tabIndex = 1);
                    },
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            if (_tabIndex == 0)
              _buildSongsTab(s, pal, hairline)
            else
              _buildLyricsTab(s, pal, hairline),
          ],
        ),
      ),
    );
  }

  Widget _buildSongsTab(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final filterLyric = _lyricFor(_lyricFilterId);
    final visible = filterLyric == null
        ? _favorites
        : _favorites
              .where((f) => f.lyricId == filterLyric.id)
              .toList(growable: false);

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (filterLyric != null) ...[
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    s.radioLyricOriginTag(filterLyric.title),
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
                  onPressed: () {
                    HapticFeedback.selectionClick();
                    setState(() => _lyricFilterId = null);
                  },
                  child: Text(
                    s.radioShowAllSongs,
                    style: const TextStyle(color: sheetMuted, fontSize: 12),
                  ),
                ),
              ],
            ),
          ),
        ],
        if (visible.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 12),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                PlayerIcon(
                  PlayerSymbol.heart,
                  size: 28,
                  color: sheetMuted.withValues(alpha: 0.55),
                ),
                const SizedBox(height: 12),
                Text(
                  s.radioSongsEmptyTitle,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    color: sheetInk,
                    fontSize: 15,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  s.radioSongsEmptyHint,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    color: sheetMuted,
                    fontSize: 13,
                    height: 1.45,
                  ),
                ),
              ],
            ),
          )
        else
          for (int i = 0; i < visible.length; i++) ...[
            if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
            _SongRow(
              favorite: visible[i],
              station: _stationFor(visible[i].presetId),
              originLyric: _lyricFor(visible[i].lyricId),
              active: visible[i].id == _activeFavId,
              playing:
                  visible[i].id == _activeFavId &&
                  _favPlaybackState == MusicPlaybackState.playing,
              accent: pal.accent,
              onPlay: () => _handleFavoriteTap(visible[i].id),
              onDelete: () => _deleteFavorite(visible[i].id),
            ),
          ],
      ],
    );
  }

  Widget _buildLyricsTab(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (_lyrics.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 12),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  s.radioLyricsEmptyTitle,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    color: sheetInk,
                    fontSize: 15,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  s.radioLyricsEmptyHint,
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: sheetMuted, fontSize: 13),
                ),
              ],
            ),
          )
        else
          for (int i = 0; i < _lyrics.length; i++) ...[
            if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
            _LyricDraftRow(
              draft: _lyrics[i],
              linkedSongsCount: _songCountForLyric(_lyrics[i].id),
              accent: pal.accent,
              onTapDraft: () {
                HapticFeedback.selectionClick();
                widget.onSelectLyric(_lyrics[i]);
              },
              onTapSongsCount: () => _drillIntoLyricSongs(_lyrics[i].id),
              onDelete:
                  !_lyrics[i].isBuiltIn && widget.onDeleteLyric != null
                  ? () => _deleteLyric(_lyrics[i].id)
                  : null,
            ),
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
                  Expanded(
                    child: Text(
                      s.radioBackToInstrumental,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: sheetMuted.withValues(alpha: 0.9),
                        fontSize: 12.5,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    s.radioSwitchAction,
                    style: TextStyle(
                      color: pal.accent,
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _TabButton extends StatelessWidget {
  const _TabButton({
    super.key,
    required this.label,
    required this.selected,
    required this.accent,
    required this.hairline,
    required this.onTap,
  });

  final String label;
  final bool selected;
  final Color accent;
  final Color hairline;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      child: Container(
        constraints: const BoxConstraints(minHeight: 48),
        alignment: Alignment.center,
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
        decoration: BoxDecoration(
          border: Border(
            bottom: BorderSide(
              color: selected ? accent : hairline,
              width: selected ? 1.8 : 0.8,
            ),
          ),
        ),
        child: Text(
          label,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: selected ? sheetInk : sheetMuted,
            fontSize: 13.5,
            fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
          ),
        ),
      ),
    );
  }
}

class _SongRow extends StatelessWidget {
  const _SongRow({
    required this.favorite,
    required this.station,
    required this.originLyric,
    required this.active,
    required this.playing,
    required this.accent,
    required this.onPlay,
    required this.onDelete,
  });

  final MusicFavorite favorite;
  final FmStation station;
  final LyricDraft? originLyric;
  final bool active;
  final bool playing;
  final Color accent;
  final VoidCallback onPlay;
  final VoidCallback onDelete;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final sanitized = sanitizeFavoriteTitle(favorite.title);
    final displayTitle = sanitized.isNotEmpty
        ? sanitized
        : station.displayName(s);
    final originLabel = originLyric != null
        ? s.radioLyricOriginTag(originLyric!.title)
        : s.radioInstrumentalTag;
    final meta =
        '$originLabel · FM ${station.formattedFrequency} · ${favorite.formattedDuration}';

    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('radio_fav_play_${favorite.id}'),
            onTap: onPlay,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 54),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
                child: Row(
                  children: [
                    Icon(
                      playing ? Icons.pause_rounded : Icons.play_arrow_rounded,
                      size: 22,
                      color: active ? accent : sheetInk,
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            displayTitle,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: active ? accent : sheetInk,
                              fontSize: 14.5,
                              fontWeight: FontWeight.w500,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Text(
                            meta,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                              color: sheetMuted,
                              fontSize: 12,
                              fontFeatures: [FontFeature.tabularFigures()],
                            ),
                          ),
                        ],
                      ),
                    ),
                    if (playing) ...[
                      const SizedBox(width: 8),
                      Text(
                        s.radioPlayingTag,
                        style: TextStyle(
                          color: accent,
                          fontSize: 11.5,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ),
        IconButton(
          key: Key('radio_fav_delete_${favorite.id}'),
          tooltip: s.radioDeleteFavoriteTooltip,
          onPressed: onDelete,
          constraints: const BoxConstraints.tightFor(width: 48, height: 48),
          icon: PlayerIcon(
            PlayerSymbol.trash,
            size: 18,
            color: sheetMuted.withValues(alpha: 0.85),
          ),
        ),
      ],
    );
  }
}

class _LyricDraftRow extends StatelessWidget {
  const _LyricDraftRow({
    required this.draft,
    required this.linkedSongsCount,
    required this.accent,
    required this.onTapDraft,
    required this.onTapSongsCount,
    this.onDelete,
  });

  final LyricDraft draft;
  final int linkedSongsCount;
  final Color accent;
  final VoidCallback onTapDraft;
  final VoidCallback onTapSongsCount;
  final VoidCallback? onDelete;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final subtitle = draft.previewLine.isNotEmpty
        ? draft.previewLine
        : (draft.isBuiltIn ? s.radioLyricBuiltinHint : '');

    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('radio_lyric_${draft.id}'),
            onTap: onTapDraft,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 56),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      draft.title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                    if (subtitle.isNotEmpty) ...[
                      const SizedBox(height: 2),
                      Text(
                        subtitle,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(color: sheetMuted, fontSize: 12),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ),
        if (linkedSongsCount > 0)
          InkWell(
            key: Key('radio_lyric_count_${draft.id}'),
            onTap: onTapSongsCount,
            borderRadius: BorderRadius.circular(8),
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 44),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 8),
                child: Center(
                  child: Text(
                    '${s.radioLyricSongCount(linkedSongsCount)} ›',
                    style: TextStyle(
                      color: accent,
                      fontSize: 12,
                      fontWeight: FontWeight.w500,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
              ),
            ),
          )
        else
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 8),
            child: Text(
              draft.isBuiltIn ? '›' : s.radioLyricNoSongsYet,
              style: TextStyle(
                color: sheetMuted.withValues(alpha: 0.72),
                fontSize: 12,
              ),
            ),
          ),
        if (onDelete != null)
          IconButton(
            key: Key('radio_lyric_delete_${draft.id}'),
            tooltip: s.radioDeleteFavoriteTooltip,
            onPressed: onDelete,
            constraints: const BoxConstraints.tightFor(width: 44, height: 48),
            icon: PlayerIcon(
              PlayerSymbol.trash,
              size: 17,
              color: sheetMuted.withValues(alpha: 0.7),
            ),
          ),
      ],
    );
  }
}
