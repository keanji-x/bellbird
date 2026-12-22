import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import 'music_radio_models.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';

/// v4 cardless hairline drawer switching between curated radio channels and
/// locally saved 48 kHz stereo WAV clips. Never exposes absolute file paths.
Future<void> showRadioStationLibrarySheet({
  required BuildContext context,
  required MorandiPalette palette,
  required String activePresetId,
  required List<MusicFavorite> favorites,
  required String? playingFavoriteId,
  MusicPlaybackState playbackState = MusicPlaybackState.idle,
  required ValueChanged<String> onSelectPreset,
  required ValueChanged<String> onPlayFavorite,
  required Future<bool> Function(String id) onDeleteFavorite,
  int initialTab = 0,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _RadioLibrarySheetContent(
        palette: palette,
        activePresetId: activePresetId,
        favorites: favorites,
        playingFavoriteId: playingFavoriteId,
        playbackState: playbackState,
        initialTab: initialTab,
        onSelectPreset: (presetId) {
          onSelectPreset(presetId);
          Navigator.of(ctx).pop();
        },
        onPlayFavorite: onPlayFavorite,
        onDeleteFavorite: onDeleteFavorite,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _RadioLibrarySheetContent extends StatefulWidget {
  const _RadioLibrarySheetContent({
    required this.palette,
    required this.activePresetId,
    required this.favorites,
    required this.playingFavoriteId,
    required this.playbackState,
    required this.onSelectPreset,
    required this.onPlayFavorite,
    required this.onDeleteFavorite,
    required this.initialTab,
  });

  final MorandiPalette palette;
  final String activePresetId;
  final List<MusicFavorite> favorites;
  final String? playingFavoriteId;
  final MusicPlaybackState playbackState;
  final ValueChanged<String> onSelectPreset;
  final ValueChanged<String> onPlayFavorite;
  final Future<bool> Function(String id) onDeleteFavorite;
  final int initialTab;

  @override
  State<_RadioLibrarySheetContent> createState() =>
      _RadioLibrarySheetContentState();
}

class _RadioLibrarySheetContentState extends State<_RadioLibrarySheetContent> {
  late int _tabIndex;
  late List<MusicFavorite> _favorites;
  late String? _activeFavId;
  late MusicPlaybackState _favPlaybackState;

  @override
  void initState() {
    super.initState();
    _tabIndex = widget.initialTab.clamp(0, 1);
    _favorites = List<MusicFavorite>.of(widget.favorites);
    _activeFavId = widget.playingFavoriteId;
    _favPlaybackState = widget.playbackState;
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

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = sheetInk.withValues(alpha: 0.12);

    return SheetContainer(
      key: const Key('radio_library_sheet'),
      tint: pal.surfaceFlat,
      title: s.radioLibrarySheetTitle,
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Hairline segmented tab bar
            Row(
              children: [
                Expanded(
                  child: _TabButton(
                    key: const Key('radio_tab_presets'),
                    label: s.radioTabChannels,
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
                    key: const Key('radio_tab_favorites'),
                    label: '${s.radioTabFavorites} (${_favorites.length})',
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
              _buildPresetsList(s, pal, hairline)
            else
              _buildFavoritesList(s, pal, hairline),
          ],
        ),
      ),
    );
  }

  Widget _buildPresetsList(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (int i = 0; i < RadioPreset.defaultPresets.length; i++) ...[
          if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
          _PresetRow(
            preset: RadioPreset.defaultPresets[i],
            active: RadioPreset.defaultPresets[i].id == widget.activePresetId,
            accent: pal.accent,
            onTap: () {
              HapticFeedback.selectionClick();
              widget.onSelectPreset(RadioPreset.defaultPresets[i].id);
            },
          ),
        ],
      ],
    );
  }

  Widget _buildFavoritesList(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    if (_favorites.isEmpty) {
      return Padding(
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
              s.radioFavoritesEmptyTitle,
              textAlign: TextAlign.center,
              style: const TextStyle(
                color: sheetInk,
                fontSize: 15,
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              s.radioFavoritesEmptyHint,
              textAlign: TextAlign.center,
              style: const TextStyle(
                color: sheetMuted,
                fontSize: 13,
                height: 1.45,
              ),
            ),
          ],
        ),
      );
    }
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (int i = 0; i < _favorites.length; i++) ...[
          if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
          _FavoriteRow(
            favorite: _favorites[i],
            active: _favorites[i].id == _activeFavId,
            playing:
                _favorites[i].id == _activeFavId &&
                _favPlaybackState == MusicPlaybackState.playing,
            accent: pal.accent,
            onPlay: () => _handleFavoriteTap(_favorites[i].id),
            onDelete: () => _deleteFavorite(_favorites[i].id),
          ),
        ],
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

class _PresetRow extends StatelessWidget {
  const _PresetRow({
    required this.preset,
    required this.active,
    required this.accent,
    required this.onTap,
  });

  final RadioPreset preset;
  final bool active;
  final Color accent;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    return InkWell(
      key: Key('radio_preset_${preset.id}'),
      onTap: onTap,
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 48),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 12),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      preset.localizedName(s),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: active ? accent : sheetInk,
                        fontSize: 15,
                        fontWeight: active ? FontWeight.w600 : FontWeight.w500,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      '${preset.bpm} BPM · ${preset.keyscale}',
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
              if (active) ...[
                const SizedBox(width: 8),
                Text(
                  s.radioActiveTag,
                  style: TextStyle(
                    color: accent,
                    fontSize: 12,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _FavoriteRow extends StatelessWidget {
  const _FavoriteRow({
    required this.favorite,
    required this.active,
    required this.playing,
    required this.accent,
    required this.onPlay,
    required this.onDelete,
  });

  final MusicFavorite favorite;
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
        : RadioPreset.byId(favorite.presetId).localizedName(s);
    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('radio_fav_play_${favorite.id}'),
            onTap: onPlay,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 48),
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
                            s.radioClipMeta(
                              duration: favorite.formattedDuration,
                              bpm: favorite.bpm,
                              seed: favorite.seed,
                            ),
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
            size: 19,
            color: sheetMuted.withValues(alpha: 0.85),
          ),
        ),
      ],
    );
  }
}
