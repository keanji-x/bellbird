import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/l10n/app_strings.dart';
import '../../../core/platform/tts_platform_channel.dart';
import '../library/radio_library_sheet.dart';
import '../poster/braun_punch_codec.dart';
import '../poster/braun_radio_import_sheet.dart';
import '../poster/braun_radio_share_sheet.dart';
import '../studio/fm_station_sheets.dart';
import '../studio/lyric_stationery_sheet.dart';
import '../studio/radio_tune_sheet.dart';
import 'music_radio_controller.dart';
import 'music_radio_models.dart';

typedef _PosterImportResult = ({
  bool ok,
  String code,
  int? tier,
  int? rotationDeg,
  Map<String, Object?>? payload,
});

/// Coordinates Infinity FM modal sheets, poster share/import queues, and
/// incoming native poster MethodCalls outside the top-level shell.
class InfinityFmFlowCoordinator {
  InfinityFmFlowCoordinator({
    required this.controller,
    required this.bridge,
    required this.isMounted,
    required this.getContext,
    required this.getLanguageController,
    required this.showSnack,
  });

  final MusicRadioController controller;
  final VoicePlatformBridge bridge;
  final bool Function() isMounted;
  final BuildContext Function() getContext;
  final AppLanguageController Function() getLanguageController;
  final void Function(String message) showSnack;

  bool _disposed = false;
  bool _drainingImportQueue = false;
  bool _importRecheckRequested = false;
  bool _pickingPoster = false;
  final List<_PosterImportResult> _localPosterImportQueue = [];

  bool get _alive => !_disposed && isMounted();

  void dispose() {
    _disposed = true;
    _localPosterImportQueue.clear();
  }

  Future<dynamic> handleNativeCall(MethodCall call) async {
    if (!_alive) return null;
    if (call.method == 'musicPosterImported') {
      unawaited(drainPendingImportedPosters());
    } else if (call.method == 'musicPosterImportBusy') {
      showSnack(AppStrings.of(getContext()).radioImportQueueBusySnack);
    }
    return null;
  }

  Future<void> openTuneSheet() async {
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    final nextTune = await showRadioTuneSheet(
      context: getContext(),
      palette: controller.palette,
      currentTune: controller.tune,
      languageController: getLanguageController(),
      hooks: RadioComposerHooks(
        stations: controller.stations,
        hasBuiltInOverride: controller.studio.hasBuiltInOverride,
        lyricsNotebook: controller.lyricsNotebook,
        probeRecords: controller.probeRecords,
        onCreateStation: (data, paletteIndex, keyscale, timesignature) =>
            controller.createCustomStation(
              frequencyMhz: data.frequencyMhz,
              name: data.name,
              caption: data.caption,
              bpm: data.bpm,
              paletteIndex: paletteIndex,
              keyscale: keyscale,
              timesignature: timesignature,
              select: false,
            ),
        onSaveStationEdit: (id, data) => controller.saveStationEdit(
          id: id,
          frequencyMhz: data.frequencyMhz,
          customName: data.name,
          caption: data.caption,
          bpm: data.bpm,
          paletteIndex: data.paletteIndex,
        ),
        onRestoreBuiltInStation: controller.restoreBuiltInStation,
        onDeleteCustomStation: controller.deleteCustomStation,
        onSaveLyricDraft: ({id, required title, required rawLyrics}) =>
            controller.saveLyricDraft(
              id: id,
              title: title,
              rawLyrics: rawLyrics,
            ),
        onProbeRenderMode: (mode, draftTune) =>
            controller.probeRenderMode(mode, baseTune: draftTune),
        onImportPoster: () => unawaited(_pickAndImportPoster()),
        onShareStation: (st) => unawaited(_shareStationPoster(st)),
      ),
    );
    if (!_alive || nextTune == null) return;
    await controller.applyTune(nextTune, startImmediately: true);
  }

  Future<void> openBandDirectory() async {
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    await showFmBandDirectorySheet(
      context: getContext(),
      palette: controller.palette,
      stations: controller.stations,
      activeStationId: controller.station.id,
      languageController: getLanguageController(),
      onSelect: (st) => unawaited(controller.selectPreset(st.id)),
      onEdit: (st) => unawaited(_editStationFromDirectory(st)),
    );
  }

  Future<void> _editStationFromDirectory(FmStation st) async {
    if (!_alive) return;
    final res = await showFmStationEditorSheet(
      context: getContext(),
      palette: st.palette,
      allStations: controller.stations,
      existingStation: st,
      hasBuiltInOverride: controller.studio.hasBuiltInOverride(st.id),
      onShareStation: () => unawaited(_shareStationPoster(st)),
      languageController: getLanguageController(),
    );
    if (!_alive || res == null) return;
    if (res is FmStationSaved) {
      final saved = await controller.saveStationEdit(
        id: st.id,
        frequencyMhz: res.frequencyMhz,
        customName: res.name,
        caption: res.caption,
        bpm: res.bpm,
        paletteIndex: res.paletteIndex,
      );
      if (saved == null && _alive) {
        showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      }
    } else if (res is FmStationRestored) {
      final ok = await controller.restoreBuiltInStation(st.id);
      if (!ok && _alive) {
        showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      }
    } else if (res is FmStationDeleted) {
      final ok = await controller.deleteCustomStation(st.id);
      if (!ok && _alive) {
        showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      }
    }
  }

  Future<void> openLibrarySheet({int initialTab = 0}) async {
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    await Future.wait([
      controller.loadFavorites(),
      controller.loadSessionHistory(),
    ]);
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    await showRadioStationLibrarySheet(
      context: getContext(),
      palette: controller.palette,
      listenable: controller,
      favorites: controller.favorites,
      recentTracks: controller.recentTracks,
      lyrics: controller.lyricsNotebook,
      stations: controller.stations,
      stationStore: controller.studio,
      playingFavoriteId: controller.playingFavoriteId,
      playbackState: controller.state,
      liveFavorites: () => controller.favorites,
      liveRecentTracks: () => controller.recentTracks,
      liveLyrics: () => controller.lyricsNotebook,
      liveStations: () => controller.stations,
      livePlayingFavoriteId: () => controller.playingFavoriteId,
      livePlaybackState: () => controller.state,
      initialTab: initialTab,
      languageController: getLanguageController(),
      onPlayFavorite: (id) async {
        final ok = await controller.playOrToggleFavorite(id);
        if (!ok && _alive && controller.errorMessage != null) {
          showSnack(AppStrings.of(getContext()).radioFavoritePlayFailed);
        }
      },
      onDeleteFavorite: controller.deleteFavorite,
      onShareFavorite: (fav) => unawaited(_shareFavoritePoster(fav)),
      onImportPoster: () => unawaited(_pickAndImportPoster()),
      onPlayCachedTrack: (id) => unawaited(controller.playCachedTrack(id)),
      onPromoteCachedToFavorite: controller.promoteCachedToFavorite,
      onSelectLyric: (draft) {
        final nextTune = controller.tune.copyWith(
          customLyrics: draft.rawLyrics,
          activeLyricId: draft.id,
        );
        unawaited(controller.applyTune(nextTune, startImmediately: true));
      },
      onSwitchToInstrumental: () {
        final nextTune = controller.tune.copyWith(
          customLyrics: '',
          clearActiveLyricId: true,
        );
        unawaited(controller.applyTune(nextTune));
      },
      onCreateLyric: () => unawaited(_createLyricFromLibrary()),
      onDeleteLyric: controller.deleteLyricDraft,
    );
  }

  Future<void> _createLyricFromLibrary() async {
    if (!_alive) return;
    final res = await showLyricStationerySheet(
      context: getContext(),
      palette: controller.palette,
      initialTitle: '',
      initialRawLyrics: '',
      languageController: getLanguageController(),
    );
    if (!_alive || res == null || res.rawLyrics.isEmpty) return;
    final draft = await controller.saveLyricDraft(
      title: res.title,
      rawLyrics: res.rawLyrics,
    );
    if (!_alive) return;
    if (draft == null) {
      showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      return;
    }
    if (!res.saveAndSing) return;
    await controller.applyTune(
      controller.tune.copyWith(
        customLyrics: draft.rawLyrics,
        activeLyricId: draft.id,
      ),
      startImmediately: true,
    );
  }

  Future<void> saveCurrentClip() async {
    if (!_alive) return;
    final s = AppStrings.of(getContext());
    await controller.saveCurrentClip(title: controller.station.displayName(s));
  }

  Future<void> shareCurrentPoster() async {
    if (!_alive) return;
    final context = getContext();
    final s = AppStrings.of(context);
    final favId = controller.playingFavoriteId;
    if (favId != null && favId.isNotEmpty) {
      final fav = controller.favorites.where((f) => f.id == favId).firstOrNull;
      if (fav == null) {
        showSnack(s.radioShareFailedSnack);
        return;
      }
      await _shareFavoritePoster(fav);
      return;
    }
    final cachedId = controller.playingCachedId;
    if (cachedId != null && cachedId.isNotEmpty) {
      final cached = controller.recentTracks
          .where((t) => t.id == cachedId)
          .firstOrNull;
      final cachedStation = cached != null
          ? controller.stations
                .where((st) => st.id == cached.presetId)
                .firstOrNull
          : null;
      final cachedLyric = cached?.lyricId != null
          ? controller.lyricsNotebook
                .where((d) => d.id == cached!.lyricId)
                .firstOrNull
          : null;
      final payload = buildPunchPayloadForCachedTrack(
        cached,
        station: cachedStation,
        stationDisplayName: cachedStation?.displayName(s) ?? '',
        lyric: cachedLyric,
        fallbackTitle: s.radioPresetName(''),
      );
      await showBraunRadioShareSheet(
        context: context,
        palette: cachedStation?.palette ?? FmStation.defaultStations.first.palette,
        payload: payload,
        bridge: bridge,
        isCustomStation: false,
        wavKind: 'cached',
        wavId: cachedId,
        languageController: getLanguageController(),
      );
      return;
    }
    final station = controller.station;
    final tune = controller.tune;
    final payload = buildPunchPayloadForStation(
      station,
      displayName: station.displayName(s),
      seed: controller.currentSeed,
      captionOverride: tune.effectiveCaption,
      bpmOverride: tune.effectiveBpm,
      lyricsOverride: tune.effectiveLyrics,
      isRolling: tune.rollingContinuation,
      // Preserve valid seed == 0 whenever an active track segment exists.
      isTrack: controller.segmentId.isNotEmpty || controller.currentSeed > 0,
      usesBuiltinCaption: !tune.hasCustomCaption,
    );
    await showBraunRadioShareSheet(
      context: context,
      palette: station.palette,
      payload: payload,
      bridge: bridge,
      isCustomStation: !station.isBuiltIn,
      languageController: getLanguageController(),
    );
  }

  Future<void> _shareStationPoster(FmStation station) async {
    if (!_alive) return;
    final context = getContext();
    final s = AppStrings.of(context);
    final payload = buildPunchPayloadForStation(
      station,
      displayName: station.displayName(s),
      isTrack: false,
      usesBuiltinCaption:
          station.isBuiltIn && !controller.studio.hasBuiltInOverride(station.id),
    );
    await showBraunRadioShareSheet(
      context: context,
      palette: station.palette,
      payload: payload,
      bridge: bridge,
      isCustomStation: !station.isBuiltIn,
      languageController: getLanguageController(),
    );
  }

  Future<void> _shareFavoritePoster(MusicFavorite fav) async {
    if (!_alive) return;
    final context = getContext();
    final s = AppStrings.of(context);
    final station = controller.stations
        .where((st) => st.id == fav.presetId)
        .firstOrNull;
    final lyric = fav.lyricId != null
        ? controller.lyricsNotebook
              .where((d) => d.id == fav.lyricId)
              .firstOrNull
        : null;
    final payload = buildPunchPayloadForFavorite(
      fav,
      station: station,
      stationDisplayName: station?.displayName(s) ?? '',
      lyric: lyric,
      fallbackTitle: fav.formattedDuration,
    );
    await showBraunRadioShareSheet(
      context: context,
      palette: station?.palette ?? controller.palette,
      payload: payload,
      bridge: bridge,
      isCustomStation: false,
      wavKind: 'favorite',
      wavId: fav.id,
      languageController: getLanguageController(),
    );
  }

  Future<void> _pickAndImportPoster() async {
    if (!_alive || _pickingPoster) return;
    _pickingPoster = true;
    try {
      final res = await bridge.musicPickAndDecodePoster();
      if (!_alive) return;
      if (res.code == 'CANCELLED') {
        unawaited(drainPendingImportedPosters());
        return;
      }
      _localPosterImportQueue.add(res);
      await drainPendingImportedPosters();
    } finally {
      _pickingPoster = false;
    }
  }

  Future<void> drainPendingImportedPosters() async {
    if (!_alive) return;
    if (_drainingImportQueue) {
      _importRecheckRequested = true;
      return;
    }
    // Acquire the single-consumer lock synchronously BEFORE the very first await.
    _drainingImportQueue = true;
    try {
      while (_alive) {
        _importRecheckRequested = false;
        _PosterImportResult? next;
        if (_localPosterImportQueue.isNotEmpty) {
          next = _localPosterImportQueue.removeAt(0);
        } else {
          next = await bridge.musicConsumePendingImportedPoster();
        }
        if (!_alive) break;
        if (next == null) {
          if (_importRecheckRequested || _localPosterImportQueue.isNotEmpty) {
            continue;
          }
          break;
        }
        await _presentDecodedPosterResult(next);
      }
    } finally {
      _drainingImportQueue = false;
    }
  }

  Future<void> _presentDecodedPosterResult(_PosterImportResult res) async {
    if (!_alive || res.code == 'CANCELLED') return;
    final s = AppStrings.of(getContext());
    if (res.code == 'QUEUE_BUSY' || res.code == 'BUSY') {
      showSnack(s.radioImportQueueBusySnack);
      return;
    }
    if (!res.ok) {
      showSnack(s.radioImportFailedSnack);
      return;
    }
    final payload = parseDecodedPunchPayload(res.payload);
    if (payload == null) {
      showSnack(s.radioImportFailedSnack);
      return;
    }
    await controller.loadStudio();
    if (!_alive) return;
    final existingStations = controller.stations;
    final builtinStation =
        (payload.builtinStationIdx >= 0 &&
            payload.builtinStationIdx <= BraunPunchCodec.maxBuiltinStationIdx)
        ? FmStation.defaultStations[payload.builtinStationIdx]
        : null;
    final reuseBuiltin =
        builtinStation != null &&
        payload.usesBuiltinCaption &&
        payload.caption.isEmpty;
    final resolved = reuseBuiltin
        ? (frequencyMhz: builtinStation.frequencyMhz, relocated: false)
        : resolveFreeFrequencyMhz(payload.frequencyMhz, existingStations);
    final action = await showBraunRadioImportSheet(
      context: getContext(),
      payload: payload,
      tierId: res.tier ?? 0,
      resolvedFrequencyMhz: resolved.frequencyMhz,
      frequencyRelocated: resolved.relocated,
      languageController: getLanguageController(),
    );
    if (!_alive || action == null) return;

    final displayTitle = payload.title.isNotEmpty
        ? payload.title
        : (payload.stationName.isNotEmpty
              ? payload.stationName
              : (builtinStation?.displayName(s) ??
                    'FM ${resolved.frequencyMhz.toStringAsFixed(1)}'));
    final effectiveCaption = payload.caption.isNotEmpty
        ? payload.caption
        : (builtinStation?.caption ?? controller.station.caption);

    String targetStationId = controller.station.id;
    FmStation? targetStation;
    if (reuseBuiltin) {
      targetStationId = builtinStation.id;
      targetStation = builtinStation;
    } else {
      // Always pass select: false so importAndPlay performs exactly ONE unified start with payload.seed.
      final created = await controller.createCustomStation(
        frequencyMhz: resolved.frequencyMhz,
        name: (payload.stationName.isNotEmpty
                ? payload.stationName
                : displayTitle)
            .characters
            .take(12)
            .toString(),
        caption: effectiveCaption,
        bpm: payload.bpm,
        paletteIndex: payload.paletteIndex,
        keyscale: builtinStation?.keyscale ?? controller.station.keyscale,
        timesignature:
            builtinStation?.timesignature ??
            controller.station.timesignature,
        select: false,
      );
      if (!_alive) return;
      if (created == null) {
        showSnack(s.radioStudioSaveFailed);
        return;
      }
      targetStationId = created.id;
      targetStation = created;
    }

    String? savedLyricId;
    var lyricSaveFailed = false;
    if (payload.lyrics.isNotEmpty) {
      final draft = await controller.saveLyricDraft(
        title: displayTitle,
        rawLyrics: payload.lyrics,
      );
      if (!_alive) return;
      savedLyricId = draft?.id;
      lyricSaveFailed = draft == null;
    }

    if (action == BraunPosterImportAction.saveOnly) {
      if (reuseBuiltin && lyricSaveFailed) {
        showSnack(s.radioStudioSaveFailed);
      } else if (lyricSaveFailed) {
        showSnack(s.radioImportStationSavedLyricsFailedSnack);
      } else {
        showSnack(s.radioImportSavedSnack);
      }
      return;
    }

    if (lyricSaveFailed) {
      showSnack(s.radioImportStationSavedLyricsFailedSnack);
    }

    final nextTune = MusicTuneConfig(
      presetId: targetStationId,
      stationSnapshot: targetStation,
      customCaption: reuseBuiltin ? '' : effectiveCaption,
      customLyrics: payload.lyrics,
      activeLyricId: savedLyricId,
      bpm: payload.bpm,
      rollingContinuation: payload.isRolling,
      renderMode: controller.tune.renderMode,
    );
    await controller.applyTune(
      nextTune,
      startImmediately: true,
      // Honor explicit track seeds including valid seed == 0; pure station cards allocate fresh seed.
      seedOverride: payload.isTrack ? (payload.seed & 0xFFFFFFFF) : null,
    );
  }
}
