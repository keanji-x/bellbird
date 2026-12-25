import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../../../core/platform/music_bridge_api.dart';
import 'braun_punch_codec.dart';
import 'braun_radio_poster.dart';
import '../studio/fm_station_store.dart';
import '../studio/lyrics_notebook.dart';
import '../player/music_radio_models.dart';

/// Finds the nearest unoccupied frequency on the `88.0..108.0` `0.2 MHz` grid.
({double frequencyMhz, bool relocated}) resolveFreeFrequencyMhz(
  double preferred,
  Iterable<FmStation> existingStations,
) {
  final base = FmStationStore.snapFrequency(preferred);
  final occupied = existingStations.map((s) => s.frequencyMhz).toList();
  bool taken(double f) => occupied.any((o) => (o - f).abs() < 0.15);
  if (!taken(base)) return (frequencyMhz: base, relocated: false);
  for (int d = 1; d <= 100; d++) {
    final up = FmStationStore.snapFrequency(base + d * 0.2);
    if (up <= FmStationStore.maxFrequencyMhz && !taken(up)) {
      return (frequencyMhz: up, relocated: true);
    }
    final dn = FmStationStore.snapFrequency(base - d * 0.2);
    if (dn >= FmStationStore.minFrequencyMhz && !taken(dn)) {
      return (frequencyMhz: dn, relocated: true);
    }
  }
  return (frequencyMhz: base, relocated: false);
}

/// Builds a [PunchPayload] from an [FmStation] (built-in or custom).
PunchPayload buildPunchPayloadForStation(
  FmStation station, {
  required String displayName,
  int seed = 0,
  String? titleOverride,
  String? captionOverride,
  int? bpmOverride,
  String? lyricsOverride,
  bool isRolling = false,
  bool isTrack = false,
  bool usesBuiltinCaption = false,
}) {
  final builtinIdx = station.isBuiltIn
      ? FmStation.defaultStations.indexWhere((d) => d.id == station.id)
      : -1;
  final validBuiltinIdx =
      builtinIdx >= 0 && builtinIdx <= BraunPunchCodec.maxBuiltinStationIdx
      ? builtinIdx
      : BraunPunchCodec.customStationIdx;
  final effectiveCaption = (captionOverride?.trim().isNotEmpty == true)
      ? captionOverride!.trim()
      : station.caption;
  final effectiveTitle = (titleOverride?.trim().isNotEmpty == true)
      ? titleOverride!.trim()
      : displayName;
  final useBuiltinFlag =
      usesBuiltinCaption &&
      validBuiltinIdx != BraunPunchCodec.customStationIdx &&
      effectiveCaption == FmStation.defaultStations[validBuiltinIdx].caption;
  return PunchPayload(
    isTrack: isTrack,
    isRolling: isRolling,
    usesBuiltinCaption: useBuiltinFlag,
    paletteIndex: MorandiPalette.byIndex(station.paletteIndex).paletteIndex,
    frequencyMhz: station.frequencyMhz,
    bpm: (bpmOverride ?? station.bpm).clamp(60, 160),
    builtinStationIdx: validBuiltinIdx,
    seed: seed & 0xFFFFFFFF,
    title: effectiveTitle,
    stationName: displayName,
    caption: effectiveCaption,
    lyrics: (lyricsOverride ?? '').trim(),
  );
}

/// Resolves lyrics safe to attach to a historical track poster.
///
/// Prevents leaking a private lyric revision written after the track was
/// recorded:
/// - Immutable built-in samples (`lyric.isBuiltIn == true`) are always safe.
/// - Mutable user drafts are attached ONLY when both [lyric.updatedAtMs] and
///   [trackCreatedAtMs] are valid positive timestamps and
///   `lyric.updatedAtMs <= trackCreatedAtMs`.
/// - Otherwise lyrics are omitted.
String resolveHistoricalTrackLyrics({
  required LyricDraft? lyric,
  required int trackCreatedAtMs,
}) {
  if (lyric == null) return '';
  if (lyric.isBuiltIn) return lyric.rawLyrics.trim();
  if (lyric.updatedAtMs <= 0 || trackCreatedAtMs <= 0) return '';
  if (lyric.updatedAtMs > trackCreatedAtMs) return '';
  return lyric.rawLyrics.trim();
}

/// Builds a [PunchPayload] for a saved 48 kHz favorite audio track.
PunchPayload buildPunchPayloadForFavorite(
  MusicFavorite fav, {
  required FmStation? station,
  required String stationDisplayName,
  LyricDraft? lyric,
  required String fallbackTitle,
}) {
  final fallbackStation = station ?? FmStation.defaultStations.first;
  final builtinIdx = station != null && station.isBuiltIn
      ? FmStation.defaultStations.indexWhere((d) => d.id == station.id)
      : -1;
  final validBuiltinIdx =
      builtinIdx >= 0 && builtinIdx <= BraunPunchCodec.maxBuiltinStationIdx
      ? builtinIdx
      : BraunPunchCodec.customStationIdx;
  final cleanTitle = sanitizeFavoriteTitle(fav.title);
  final effectiveTitle = cleanTitle.isNotEmpty
      ? cleanTitle
      : (station != null ? stationDisplayName : fallbackTitle);
  final caption = fav.caption.trim().isNotEmpty
      ? fav.caption.trim()
      : fallbackStation.caption;
  return PunchPayload(
    isTrack: true,
    isRolling: false,
    usesBuiltinCaption:
        validBuiltinIdx != BraunPunchCodec.customStationIdx &&
        caption == FmStation.defaultStations[validBuiltinIdx].caption,
    paletteIndex:
        MorandiPalette.byIndex(fallbackStation.paletteIndex).paletteIndex,
    frequencyMhz: fallbackStation.frequencyMhz,
    bpm: (fav.bpm ?? fallbackStation.bpm).clamp(60, 160),
    builtinStationIdx: validBuiltinIdx,
    seed: fav.seed & 0xFFFFFFFF,
    title: effectiveTitle,
    stationName: station != null ? stationDisplayName : '',
    caption: caption,
    lyrics: resolveHistoricalTrackLyrics(
      lyric: lyric,
      trackCreatedAtMs: fav.createdAtMs,
    ),
  );
}

/// Builds a [PunchPayload] for a cached historical track (`MusicSessionCache`).
/// Never pulls lyrics, caption, BPM, or station from the active composer editor.
PunchPayload buildPunchPayloadForCachedTrack(
  MusicCachedTrack? cached, {
  required FmStation? station,
  required String stationDisplayName,
  LyricDraft? lyric,
  required String fallbackTitle,
}) {
  final defaultStation = FmStation.defaultStations.first;
  if (cached == null) {
    return PunchPayload(
      isTrack: true,
      isRolling: false,
      usesBuiltinCaption: false,
      paletteIndex:
          MorandiPalette.byIndex(defaultStation.paletteIndex).paletteIndex,
      frequencyMhz: defaultStation.frequencyMhz,
      bpm: 92,
      builtinStationIdx: BraunPunchCodec.customStationIdx,
      seed: 0,
      title: fallbackTitle,
      stationName: '',
      caption: '',
      lyrics: '',
    );
  }
  final resolvedStation = station ?? defaultStation;
  final builtinIdx = station != null && station.isBuiltIn
      ? FmStation.defaultStations.indexWhere((d) => d.id == station.id)
      : -1;
  final validBuiltinIdx =
      builtinIdx >= 0 && builtinIdx <= BraunPunchCodec.maxBuiltinStationIdx
      ? builtinIdx
      : BraunPunchCodec.customStationIdx;
  final cleanTitle = sanitizeFavoriteTitle(cached.title);
  final effectiveTitle = cleanTitle.isNotEmpty
      ? cleanTitle
      : (station != null ? stationDisplayName : cached.formattedDuration);
  final caption = cached.caption.trim().isNotEmpty
      ? cached.caption.trim()
      : (station?.caption ?? '');
  return PunchPayload(
    isTrack: true,
    isRolling: false,
    usesBuiltinCaption:
        validBuiltinIdx != BraunPunchCodec.customStationIdx &&
        caption == FmStation.defaultStations[validBuiltinIdx].caption,
    paletteIndex:
        MorandiPalette.byIndex(resolvedStation.paletteIndex).paletteIndex,
    frequencyMhz: resolvedStation.frequencyMhz,
    bpm: (cached.bpm ?? resolvedStation.bpm).clamp(60, 160),
    builtinStationIdx: validBuiltinIdx,
    seed: cached.seed & 0xFFFFFFFF,
    title: effectiveTitle,
    stationName: station != null ? stationDisplayName : '',
    caption: caption,
    lyrics: resolveHistoricalTrackLyrics(
      lyric: lyric,
      trackCreatedAtMs: cached.createdAtMs,
    ),
  );
}

/// Opens the "Send a Portable Radio" / "Share Custom Radio" preview drawer.
/// Handles `PunchCapacityExceeded` honestly without shrinking dots or truncating lyrics.
Future<void> showBraunRadioShareSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required PunchPayload payload,
  required MusicBridgeApi bridge,
  bool isCustomStation = false,
  String? wavKind, // 'favorite' | 'cached' | null
  String? wavId,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _BraunRadioShareSheetContent(
        palette: palette,
        initialPayload: payload,
        bridge: bridge,
        isCustomStation: isCustomStation,
        wavKind: wavKind,
        wavId: wavId,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _BraunRadioShareSheetContent extends StatefulWidget {
  const _BraunRadioShareSheetContent({
    required this.palette,
    required this.initialPayload,
    required this.bridge,
    required this.isCustomStation,
    this.wavKind,
    this.wavId,
  });

  final MorandiPalette palette;
  final PunchPayload initialPayload;
  final MusicBridgeApi bridge;
  final bool isCustomStation;
  final String? wavKind;
  final String? wavId;

  @override
  State<_BraunRadioShareSheetContent> createState() =>
      _BraunRadioShareSheetContentState();
}

class _BraunRadioShareSheetContentState
    extends State<_BraunRadioShareSheetContent> {
  final GlobalKey _posterKey = GlobalKey();
  bool _stripLyrics = false;
  bool _busy = false;
  bool _encoding = true;
  int _encodeSeq = 0;
  EncodedPunchMatrixResult? _encodeResult;
  String? _statusMessage;

  PunchPayload get _effectivePayload => _stripLyrics
      ? widget.initialPayload.withoutLyrics()
      : widget.initialPayload;

  bool get _hasWavExport =>
      widget.wavKind != null &&
      widget.wavId != null &&
      widget.wavId!.trim().isNotEmpty;

  @override
  void initState() {
    super.initState();
    _encodeCurrentPayload();
  }

  Future<void> _encodeCurrentPayload() async {
    final seq = ++_encodeSeq;
    final payload = _effectivePayload;
    Map<String, dynamic>? raw;
    try {
      raw = await widget.bridge.musicEncodePunchPoster(payload.toMap());
    } on Object {
      raw = null;
    }
    if (!mounted || seq != _encodeSeq) return;
    setState(() {
      _encoding = false;
      _encodeResult = parseEncodedPunchMatrixResult(raw);
    });
  }

  void _setStripLyrics(bool value) {
    if (_stripLyrics == value) return;
    setState(() {
      _stripLyrics = value;
      _statusMessage = null;
      _encoding = true;
      _encodeResult = null;
    });
    _encodeCurrentPayload();
  }

  Future<void> _exportAndRun(
    Future<({bool ok, String code})> Function(Uint8List png) action, {
    String? successSnack,
    String? fallbackSnack,
    required String failureSnack,
  }) async {
    if (_busy) return;
    HapticFeedback.lightImpact();
    setState(() {
      _busy = true;
      _statusMessage = null;
    });
    try {
      final png = await captureBraunRadioPosterPng(_posterKey, pixelRatio: 3.0);
      if (png == null || png.isEmpty) {
        if (mounted) setState(() => _statusMessage = failureSnack);
        return;
      }
      final res = await action(png);
      if (!mounted) return;
      if (res.ok) {
        final msg = res.code == 'SHARED_FALLBACK'
            ? (fallbackSnack ?? successSnack)
            : successSnack;
        if (msg != null) setState(() => _statusMessage = msg);
      } else {
        setState(() => _statusMessage = failureSnack);
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _shareWav(AppStrings s) async {
    if (_busy || !_hasWavExport) return;
    HapticFeedback.lightImpact();
    setState(() {
      _busy = true;
      _statusMessage = null;
    });
    try {
      final res = await widget.bridge.musicShareTrackWav(
        kind: widget.wavKind!,
        id: widget.wavId!,
        displayTitle: widget.initialPayload.title,
      );
      if (!mounted) return;
      if (!res.ok) setState(() => _statusMessage = s.radioShareWavFailedSnack);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final payload = _effectivePayload;
    final encodeResult = _encodeResult;
    final matrix = encodeResult?.matrix;
    final overflow = encodeResult?.overflow;
    final encodeError = encodeResult?.errorReason;
    final canFitWithoutLyrics =
        overflow != null &&
        !_stripLyrics &&
        encodeResult!.canFitWithoutLyrics;

    String overflowTitle = s.radioShareOverCapacityTitle;
    String overflowDetail = '';
    if (overflow != null) {
      if (overflow.reason == PunchExceedReason.fieldTooLong) {
        final fieldLabel = switch (overflow.fieldName) {
          'title' => s.radioShareFieldTitle,
          'stationName' => s.radioShareFieldStationName,
          'caption' => s.radioShareFieldCaption,
          _ => s.radioShareFieldLyrics,
        };
        overflowTitle = s.radioShareFieldTooLongTitle;
        overflowDetail = s.radioShareFieldTooLongDetail(
          fieldLabel,
          overflow.requiredBytes,
          overflow.maxBytes,
        );
      } else {
        overflowTitle = s.radioShareOverCapacityTitle;
        overflowDetail = s.radioShareOverCapacityDetail(
          overflow.requiredBytes,
          overflow.maxBytes,
        );
      }
    }

    final title = widget.isCustomStation
        ? s.radioShareStationTitle
        : s.radioShareTrackTitle;
    final fileStem = payload.title.trim().isNotEmpty
        ? payload.title.trim()
        : 'bellbird_fm_${payload.frequencyMhz.toStringAsFixed(1)}';

    return BraunSheetScaffold(
      key: const Key('braun_radio_share_sheet'),
      palette: pal,
      title: title,
      closeButtonKey: const Key('radio_share_close_btn'),
      primaryButtonLabel: s.radioShareActionPoster,
      primaryButtonKey: const Key('radio_share_poster_btn'),
      primaryEnabled: matrix != null && !_busy,
      primaryBusy: _busy,
      onPrimaryPressed: matrix != null && !_busy
          ? () => _exportAndRun(
              (png) => widget.bridge.musicSharePosterPng(
                png,
                fileNameHint: fileStem,
              ),
              failureSnack: s.radioShareFailedSnack,
            )
          : null,
      secondaryLinkLabel: !_hasWavExport ? '${s.radioShareActionSaveGallery} ›' : null,
      secondaryLinkKey: !_hasWavExport
          ? const Key('radio_share_save_gallery_btn')
          : null,
      onSecondaryLink: (!_hasWavExport && matrix != null && !_busy)
          ? () => _exportAndRun(
              (png) => widget.bridge.musicSavePosterToGallery(
                png,
                displayName: fileStem,
              ),
              successSnack: s.radioShareSavedGallerySnack,
              fallbackSnack: s.radioShareSavedFallbackSnack,
              failureSnack: s.radioShareFailedSnack,
            )
          : null,
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (_encoding) ...[
              Center(
                child: ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 272),
                  child: AspectRatio(
                    aspectRatio: 3 / 4,
                    child: Container(
                      key: const Key('radio_share_encoding_placeholder'),
                      decoration: BoxDecoration(
                        color: pal.ink.withValues(alpha: 0.06),
                        borderRadius: BorderRadius.circular(16),
                        border: Border.all(color: pal.hairline, width: 0.8),
                      ),
                      alignment: Alignment.center,
                      child: SizedBox(
                        width: 24,
                        height: 24,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: pal.accent,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 12),
            ] else if (overflow != null) ...[
              Container(
                key: const Key('radio_share_over_capacity_banner'),
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: pal.ink.withValues(alpha: 0.05),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: pal.warning.withValues(alpha: 0.55),
                    width: 0.8,
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      overflowTitle,
                      style: TextStyle(
                        color: pal.ink,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      overflowDetail,
                      style: TextStyle(
                        color: pal.iconMuted,
                        fontSize: 12.5,
                        height: 1.45,
                      ),
                    ),
                    if (canFitWithoutLyrics) ...[
                      const SizedBox(height: 12),
                      BraunPrimaryButton(
                        palette: pal,
                        buttonKey: const Key('radio_share_strip_lyrics_btn'),
                        label: s.radioShareWithoutLyricsAction,
                        onPressed: () => _setStripLyrics(true),
                      ),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 12),
            ] else if (encodeError != null) ...[
              Container(
                key: const Key('radio_share_encode_error_banner'),
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: pal.ink.withValues(alpha: 0.05),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: pal.danger.withValues(alpha: 0.55),
                    width: 0.8,
                  ),
                ),
                child: Text(
                  s.radioShareFailedSnack,
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 13.5,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
              const SizedBox(height: 12),
            ] else if (matrix != null) ...[
              Center(
                child: ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 272),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(16),
                    child: RepaintBoundary(
                      key: _posterKey,
                      child: BraunRadioPoster(
                        payload: payload,
                        matrix: matrix,
                        isCustomStation: widget.isCustomStation,
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              if (_stripLyrics && widget.initialPayload.lyrics.isNotEmpty)
                Center(
                  child: TextButton(
                    key: const Key('radio_share_restore_lyrics_btn'),
                    onPressed: () => _setStripLyrics(false),
                    child: Text(
                      s.radioShareRestoreLyricsAction,
                      style: TextStyle(color: pal.iconMuted, fontSize: 12.5),
                    ),
                  ),
                ),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Container(
                      width: 6,
                      height: 6,
                      decoration: BoxDecoration(
                        color: pal.accent,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 7),
                    Flexible(
                      child: Text(
                        s.radioShareDecoderHint,
                        textAlign: TextAlign.center,
                        style: TextStyle(
                          color: pal.iconMuted,
                          fontSize: 12,
                          height: 1.4,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 6),
              Text(
                s.radioImportTierBadge(
                  matrix.tier.id,
                  matrix.tier.cols,
                  matrix.tier.rows,
                ),
                key: const Key('radio_share_tier_badge'),
                textAlign: TextAlign.center,
                style: TextStyle(
                  color: pal.iconMuted,
                  fontSize: 11,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
            ],
            if (_statusMessage != null) ...[
              const SizedBox(height: 8),
              Text(
                _statusMessage!,
                key: const Key('radio_share_status_msg'),
                textAlign: TextAlign.center,
                style: TextStyle(color: pal.accent, fontSize: 12.5),
              ),
            ],
            if (_hasWavExport) ...[
              const SizedBox(height: 10),
              Divider(height: 1, thickness: 0.8, color: pal.hairline),
              const SizedBox(height: 4),
              Wrap(
                alignment: WrapAlignment.center,
                crossAxisAlignment: WrapCrossAlignment.center,
                spacing: 14,
                runSpacing: 4,
                children: [
                  _ShareSecondaryLink(
                    key: const Key('radio_share_save_gallery_btn'),
                    palette: pal,
                    icon: PlayerSymbol.back,
                    rotateDown: true,
                    label: s.radioShareActionSaveGallery,
                    enabled: matrix != null && !_busy,
                    onTap: () => _exportAndRun(
                      (png) => widget.bridge.musicSavePosterToGallery(
                        png,
                        displayName: fileStem,
                      ),
                      successSnack: s.radioShareSavedGallerySnack,
                      fallbackSnack: s.radioShareSavedFallbackSnack,
                      failureSnack: s.radioShareFailedSnack,
                    ),
                  ),
                  _ShareSecondaryLink(
                    key: const Key('radio_share_wav_btn'),
                    palette: pal,
                    icon: PlayerSymbol.waveform,
                    label: s.radioShareActionWav,
                    enabled: !_busy,
                    onTap: () => _shareWav(s),
                  ),
                ],
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _ShareSecondaryLink extends StatelessWidget {
  const _ShareSecondaryLink({
    super.key,
    required this.palette,
    required this.icon,
    required this.label,
    required this.enabled,
    required this.onTap,
    this.rotateDown = false,
  });

  final MorandiPalette palette;
  final PlayerSymbol icon;
  final String label;
  final bool enabled;
  final VoidCallback onTap;
  final bool rotateDown;

  @override
  Widget build(BuildContext context) {
    final fg = enabled
        ? palette.iconMuted
        : palette.iconMuted.withValues(alpha: 0.45);
    Widget glyph = PlayerIcon(icon, size: 15, color: fg);
    if (rotateDown) {
      glyph = Transform.rotate(angle: -1.5707963, child: glyph);
    }
    return InkWell(
      onTap: enabled ? onTap : null,
      borderRadius: BorderRadius.circular(8),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 44),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              glyph,
              const SizedBox(width: 6),
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: fg,
                    fontSize: 13,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
