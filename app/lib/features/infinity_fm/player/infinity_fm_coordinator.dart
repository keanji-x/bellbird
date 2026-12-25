import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../../core/l10n/app_strings.dart';
import '../../../core/platform/tts_platform_channel.dart';
import '../library/radio_library_sheet.dart';
import '../poster/braun_punch_codec.dart';
import '../poster/braun_radio_import_sheet.dart';
import '../poster/braun_radio_share_sheet.dart';
import '../studio/lyric_stationery_sheet.dart';
import '../studio/lyrics_notebook.dart';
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

/// Coordinates Infinity FM modal sheets and in-app poster share/import flows
/// outside the top-level shell.
class InfinityFmFlowCoordinator {
  InfinityFmFlowCoordinator({
    required this.controller,
    required this.bridge,
    required this.isMounted,
    required this.getContext,
    required this.getLanguageController,
    required this.showSnack,
    this.awaitActivationReady,
  }) {
    controller.addListener(_handlePendingFavoritesChanged);
  }

  final MusicRadioController controller;
  final VoicePlatformBridge bridge;
  final bool Function() isMounted;
  final BuildContext Function() getContext;
  final AppLanguageController Function() getLanguageController;
  final void Function(String message) showSnack;
  final Future<bool> Function()? awaitActivationReady;

  final Set<String> _pendingFavoriteTakeIds = <String>{};
  bool _disposed = false;
  bool _pickingPoster = false;

  bool get _alive => !_disposed && isMounted();

  bool get _isControllerSessionActive =>
      controller.isPlaying ||
      controller.isPaused ||
      controller.isGenerating ||
      controller.continuousRadioActive;

  void _handlePendingFavoritesChanged() {
    if (_pendingFavoriteTakeIds.isEmpty || !_alive) return;
    for (final takeId in List<String>.of(_pendingFavoriteTakeIds)) {
      final status = controller.favoriteStatusFor(takeId);
      if (status == TakeFavoriteStatus.saved ||
          status == TakeFavoriteStatus.notFavorited) {
        _pendingFavoriteTakeIds.remove(takeId);
      } else if (status == TakeFavoriteStatus.failed) {
        _pendingFavoriteTakeIds.remove(takeId);
        showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      }
    }
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _pendingFavoriteTakeIds.clear();
    controller.removeListener(_handlePendingFavoritesChanged);
  }

  Map<String, FmStationReadiness> _mapStationReadiness() => {
    for (final entry in controller.stationReadinessMap.entries)
      entry.key: switch (entry.value) {
        StationReadiness.ready => FmStationReadiness.ready,
        StationReadiness.loading => FmStationReadiness.loading,
        StationReadiness.cold => FmStationReadiness.cold,
      },
  };

  MusicTrackPlan _compileLyricEstimate(
    String rawLyrics,
    FmStation station,
    int bpm, {
    String? captionOverride,
  }) {
    final String baseCaption;
    if (captionOverride != null) {
      final trimmedOverride = captionOverride.trim();
      baseCaption = trimmedOverride.isNotEmpty
          ? trimmedOverride
          : station.caption;
    } else {
      final savedCustomCaption =
          controller.tune.presetId == station.id &&
              controller.tune.hasCustomCaption
          ? controller.tune.customCaption.trim()
          : '';
      baseCaption = savedCustomCaption.isNotEmpty
          ? savedCustomCaption
          : station.caption;
    }
    return MusicPromptCompiler.compile(
      stationId: station.id,
      stationRevision: station.stationRevision,
      baseCaption: baseCaption,
      bpm: bpm,
      keyscale: station.keyscale,
      timesignature: station.timesignature,
      seed: 0,
      renderMode: controller.tune.renderMode,
      mode: MusicPlaybackMode.lockedOneShot,
      lyrics: rawLyrics,
      capabilities: controller.capabilities,
    );
  }

  String? _formatDurationEstimate(
    BuildContext ctx,
    String rawLyrics,
    FmStation station,
    int bpm, {
    String? captionOverride,
  }) {
    final plan = _compileLyricEstimate(
      rawLyrics,
      station,
      bpm,
      captionOverride: captionOverride,
    );
    if (!plan.isVocal) return null;
    final totalSecs = plan.durationSecs.round().clamp(0, 3599);
    final mins = totalSecs ~/ 60;
    final secs = totalSecs % 60;
    final formatted = '$mins:${secs.toString().padLeft(2, '0')}';
    final s = AppStrings.of(ctx);
    if (plan.exceedsLyricCapacity) {
      return s.radioLyricEstimateOverCapacity(formatted);
    }
    if (plan.exceedsTextBudget) {
      return s.radioLyricEstimateOverCombinedBudget(formatted);
    }
    return s.radioLyricEstimateDuration(formatted);
  }

  bool _isOverLyricCapacity(
    String rawLyrics,
    FmStation station,
    int bpm, {
    String? captionOverride,
  }) {
    final plan = _compileLyricEstimate(
      rawLyrics,
      station,
      bpm,
      captionOverride: captionOverride,
    );
    return plan.isVocal &&
        (plan.exceedsLyricCapacity || plan.exceedsTextBudget);
  }

  String? _buildLiveAudioHint(BuildContext ctx) {
    if (!controller.isPlaying) return null;
    final s = AppStrings.of(ctx);
    final st = controller.station;
    return s.radioLyricLiveAudioPlayingHint(
      'FM ${st.formattedFrequency} ${st.shortDisplayName(s)}',
    );
  }

  ({
    bool active,
    bool sessionActive,
    MusicPlaybackState state,
    String presetId,
    MusicPlaybackMode mode,
    String? pinnedLyricId,
    String? activeTakeId,
    String segmentId,
    String? playingFavoriteId,
  }) _capturePlaybackGuard() => (
    active: controller.active,
    sessionActive: _isControllerSessionActive,
    state: controller.state,
    presetId: controller.station.id,
    mode: controller.playbackMode,
    pinnedLyricId: controller.pinnedLyricId,
    activeTakeId: controller.activeTake?.takeId,
    segmentId: controller.segmentId,
    playingFavoriteId: controller.playingFavoriteId,
  );

  bool _hasExternalPlaybackChange(
    ({
      bool active,
      bool sessionActive,
      MusicPlaybackState state,
      String presetId,
      MusicPlaybackMode mode,
      String? pinnedLyricId,
      String? activeTakeId,
      String segmentId,
      String? playingFavoriteId,
    })
    snap,
  ) {
    if (snap.active && !controller.active) return true;
    if (controller.state != snap.state) {
      // Allow natural generating -> playing progression only; any other state
      // transition (including playing -> paused or active -> idle) aborts.
      final isNaturalStart =
          snap.state == MusicPlaybackState.generating &&
          controller.state == MusicPlaybackState.playing;
      if (!isNaturalStart) return true;
    }
    if (snap.sessionActive &&
        !_isControllerSessionActive &&
        controller.state == MusicPlaybackState.idle) {
      return true;
    }
    if (!snap.sessionActive && _isControllerSessionActive) return true;
    if (controller.station.id != snap.presetId) return true;
    if (controller.playbackMode != snap.mode) return true;
    if (controller.pinnedLyricId != snap.pinnedLyricId) return true;
    if (controller.activeTake?.takeId != snap.activeTakeId) return true;
    if (controller.segmentId != snap.segmentId) return true;
    if (controller.playingFavoriteId != snap.playingFavoriteId) return true;
    return false;
  }

  Future<({LyricDraft? draft, bool aborted})> _saveLyricDraftGuarded({
    String? id,
    required String title,
    required String rawLyrics,
    required bool trackExternalChange,
  }) async {
    if (!trackExternalChange) {
      final saved = await controller.saveLyricDraft(
        id: id,
        title: title,
        rawLyrics: rawLyrics,
      );
      return (draft: saved, aborted: false);
    }
    final snap = _capturePlaybackGuard();
    var aborted = false;
    void onNotify() {
      if (_hasExternalPlaybackChange(snap)) {
        aborted = true;
      }
    }

    controller.addListener(onNotify);
    LyricDraft? saved;
    try {
      saved = await controller.saveLyricDraft(
        id: id,
        title: title,
        rawLyrics: rawLyrics,
      );
    } finally {
      controller.removeListener(onNotify);
    }
    if (_hasExternalPlaybackChange(snap)) {
      aborted = true;
    }
    return (draft: saved, aborted: aborted);
  }

  Future<void> openTuneSheet() async {
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    final openedActive = controller.active;
    final beforeTune = controller.tune;
    var abortedByExternalChange = false;
    final nextTune = await showRadioTuneSheet(
      context: getContext(),
      palette: controller.palette,
      currentTune: beforeTune,
      languageController: getLanguageController(),
      hooks: RadioComposerHooks(
        capabilities: controller.capabilities,
        stations: controller.stations,
        stationReadiness: _mapStationReadiness(),
        readinessListenable: controller,
        liveStationReadiness: _mapStationReadiness,
        estimateDurationLabel: (raw, st, bpm) => _formatDurationEstimate(
          getContext(),
          raw,
          st,
          bpm,
          captionOverride: st.caption,
        ),
        isDurationOverCapacity: (raw, st, bpm) => _isOverLyricCapacity(
          raw,
          st,
          bpm,
          captionOverride: st.caption,
        ),
        liveAudioListenable: controller,
        liveAudioHintBuilder: _buildLiveAudioHint,
        hasBuiltInOverride: controller.studio.hasBuiltInOverride,
        lyricsNotebook: controller.lyricsNotebook,
        liveLyricsNotebook: () => controller.lyricsNotebook,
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
        onSaveLyricDraft: ({id, required title, required rawLyrics}) async {
          abortedByExternalChange = false;
          final outcome = await _saveLyricDraftGuarded(
            id: id,
            title: title,
            rawLyrics: rawLyrics,
            trackExternalChange: true,
          );
          abortedByExternalChange = outcome.draft != null && outcome.aborted;
          return outcome.draft;
        },
        onManualApply: () => abortedByExternalChange = false,
        onDeleteLyricDraft: controller.deleteLyricDraft,
        onProbeRenderMode: (mode, draftTune) =>
            controller.probeRenderMode(mode, baseTune: draftTune),
        onImportPoster: () => unawaited(_pickAndImportPoster()),
        onShareStation: (st) => unawaited(_shareStationPoster(st)),
      ),
    );
    if (!_alive ||
        (openedActive && !controller.active) ||
        abortedByExternalChange ||
        nextTune == null) {
      return;
    }
    final targetLyricId = nextTune.activeLyricId;
    final hasTargetLyrics =
        targetLyricId != null &&
        (nextTune.customLyrics ?? '').trim().isNotEmpty;
    final targetLyric = targetLyricId == null
        ? null
        : controller.studio.lyricById(targetLyricId);
    final isUnpromotedPrivateDraft =
        hasTargetLyrics &&
        targetLyric != null &&
        !targetLyric.isBuiltIn &&
        !targetLyric.inRadioPool;
    final isPureStationSwitch =
        nextTune.presetId != beforeTune.presetId &&
        nextTune.customCaption.trim().isEmpty &&
        nextTune.bpm == null &&
        nextTune.keyscale == null &&
        nextTune.rollingContinuation == beforeTune.rollingContinuation &&
        nextTune.renderMode == beforeTune.renderMode &&
        nextTune.activeLyricId == beforeTune.activeLyricId &&
        (nextTune.customLyrics ?? '') == (beforeTune.customLyrics ?? '') &&
        !isUnpromotedPrivateDraft;
    if (isPureStationSwitch) {
      final isReady =
          controller.stationReadiness(nextTune.presetId) ==
          StationReadiness.ready;
      await controller.selectStation(
        nextTune.presetId,
        startImmediately: !(_isControllerSessionActive && isReady),
      );
      return;
    }
    if (controller.playbackMode == MusicPlaybackMode.lockedOneShot &&
        nextTune.activeLyricId == null &&
        (nextTune.customLyrics ?? '').trim().isEmpty) {
      final onlyLyricCleared =
          nextTune.presetId == beforeTune.presetId &&
          nextTune.customCaption.trim() == beforeTune.customCaption.trim() &&
          nextTune.bpm == beforeTune.bpm &&
          nextTune.keyscale == beforeTune.keyscale &&
          nextTune.rollingContinuation == beforeTune.rollingContinuation &&
          nextTune.renderMode == beforeTune.renderMode;
      if (onlyLyricCleared) {
        await controller.unlockLyricToRadio(startImmediately: true);
      } else {
        final stationBeforeStop = controller.station.id;
        if (_isControllerSessionActive ||
            controller.state == MusicPlaybackState.error) {
          await controller.stop();
          if (!_alive ||
              (openedActive && !controller.active) ||
              controller.state != MusicPlaybackState.idle ||
              controller.station.id != stationBeforeStop) {
            return;
          }
        }
        await controller.unlockLyricToRadio(startImmediately: false);
        if (!_alive ||
            (openedActive && !controller.active) ||
            controller.state != MusicPlaybackState.idle ||
            controller.station.id != stationBeforeStop) {
          return;
        }
        await controller.applyTune(nextTune, startImmediately: true);
      }
      return;
    }
    final shouldSingLyricAtomically =
        hasTargetLyrics &&
        (targetLyricId != beforeTune.activeLyricId || isUnpromotedPrivateDraft);
    if (shouldSingLyricAtomically) {
      final onlyLyricChanged =
          nextTune.presetId == beforeTune.presetId &&
          nextTune.customCaption.trim() == beforeTune.customCaption.trim() &&
          nextTune.bpm == beforeTune.bpm &&
          nextTune.keyscale == beforeTune.keyscale &&
          nextTune.rollingContinuation == beforeTune.rollingContinuation &&
          nextTune.renderMode == beforeTune.renderMode;
      if (onlyLyricChanged) {
        await controller.singLyricImmediately(targetLyricId);
      } else {
        final stationBeforeStop = controller.station.id;
        if (_isControllerSessionActive ||
            controller.state == MusicPlaybackState.error) {
          await controller.stop();
          if (!_alive ||
              (openedActive && !controller.active) ||
              controller.state != MusicPlaybackState.idle ||
              controller.station.id != stationBeforeStop) {
            return;
          }
        }
        await controller.applyTune(nextTune, startImmediately: false);
        if (!_alive ||
            (openedActive && !controller.active) ||
            controller.state != MusicPlaybackState.idle ||
            controller.station.id != nextTune.presetId) {
          return;
        }
        await controller.singLyricImmediately(targetLyricId);
      }
      return;
    }
    await controller.applyTune(nextTune, startImmediately: true);
  }

  Future<void> openBandDirectory() => openTuneSheet();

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
        unawaited(controller.lockLyric(draft.id, startImmediately: true));
      },
      onSwitchToInstrumental: () {
        if (controller.playbackMode == MusicPlaybackMode.lockedOneShot) {
          unawaited(controller.unlockLyricToRadio(startImmediately: false));
          return;
        }
        final nextTune = controller.tune.copyWith(
          customLyrics: '',
          clearActiveLyricId: true,
        );
        unawaited(controller.applyTune(nextTune));
      },
      onCreateLyric: () => unawaited(_openLyricStationeryFlow()),
      onDeleteLyric: controller.deleteLyricDraft,
      onEditDraft: (draft) =>
          unawaited(_openLyricStationeryFlow(existing: draft)),
    );
  }

  Future<void> openWriteSongSheet() async {
    if (!_alive || ModalRoute.of(getContext())?.isCurrent != true) return;
    await _openLyricStationeryFlow();
  }

  Future<void> _openLyricStationeryFlow({LyricDraft? existing}) async {
    if (!_alive) return;
    final openedActive = controller.active;
    LyricDraft? persistedDraft = existing;
    ({
      bool active,
      bool sessionActive,
      MusicPlaybackState state,
      String presetId,
      MusicPlaybackMode mode,
      String? pinnedLyricId,
      String? activeTakeId,
      String segmentId,
      String? playingFavoriteId,
    })? saveStartSnapshot;
    var saveAbortedByExternalChange = false;
    final station = controller.station;
    final bpm = controller.tune.effectiveBpm;
    final res = await showLyricStationerySheet(
      context: getContext(),
      palette: controller.palette,
      initialTitle: existing?.title ?? '',
      initialRawLyrics: existing?.rawLyrics ?? '',
      existingDraftId: existing?.id,
      liveAudioListenable: controller,
      liveAudioHintBuilder: _buildLiveAudioHint,
      estimateDurationLabel: (raw) =>
          _formatDurationEstimate(getContext(), raw, station, bpm),
      isDurationOverCapacity: (raw) => _isOverLyricCapacity(raw, station, bpm),
      languageController: getLanguageController(),
      onSaveDraft: (draftResult) async {
        if (!_alive || draftResult.rawLyrics.isEmpty) return true;
        saveAbortedByExternalChange = false;
        saveStartSnapshot = draftResult.saveAndSing
            ? _capturePlaybackGuard()
            : null;
        final outcome = await _saveLyricDraftGuarded(
          id: draftResult.existingDraftId,
          title: draftResult.title,
          rawLyrics: draftResult.rawLyrics,
          trackExternalChange: draftResult.saveAndSing,
        );
        if (outcome.draft == null) return false;
        persistedDraft = outcome.draft;
        saveAbortedByExternalChange = outcome.aborted;
        return true;
      },
      onDeleteDraft: (existing != null && !existing.isBuiltIn)
          ? controller.deleteLyricDraft
          : null,
    );
    if (!_alive ||
        (openedActive && !controller.active) ||
        res == null ||
        res.rawLyrics.isEmpty) {
      return;
    }
    final draft = persistedDraft;
    if (draft == null) {
      showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      return;
    }
    if (!res.saveAndSing) return;
    final snap = saveStartSnapshot;
    if (saveAbortedByExternalChange ||
        (snap != null && _hasExternalPlaybackChange(snap))) {
      return;
    }
    await controller.singLyricImmediately(draft.id);
  }

  Future<void> saveCurrentClip() async {
    if (!_alive) return;
    final activeTake = controller.activeTake;
    if (activeTake != null) {
      if (controller.favoriteStatusFor(activeTake.takeId) ==
          TakeFavoriteStatus.saved) {
        return;
      }
      final status = await controller.requestFavoriteTake(activeTake.takeId);
      if (status == TakeFavoriteStatus.pendingEof) {
        _pendingFavoriteTakeIds.add(activeTake.takeId);
      } else if (status == TakeFavoriteStatus.saved) {
        _pendingFavoriteTakeIds.remove(activeTake.takeId);
      } else if (status == TakeFavoriteStatus.failed && _alive) {
        _pendingFavoriteTakeIds.remove(activeTake.takeId);
        showSnack(AppStrings.of(getContext()).radioStudioSaveFailed);
      }
      return;
    }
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

  Future<void> importPoster() => _pickAndImportPoster();

  Future<void> _pickAndImportPoster() async {
    if (!_alive || _pickingPoster) return;
    _pickingPoster = true;
    try {
      final res = await bridge.musicPickAndDecodePoster();
      if (!_alive || res.code == 'CANCELLED') return;
      await _presentDecodedPosterResult(res);
    } finally {
      _pickingPoster = false;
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
    if (awaitActivationReady != null) {
      final ready = await awaitActivationReady!();
      if (!ready || !_alive) return;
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
      targetStation = builtinStation.copyWith(
        paletteIndex: payload.paletteIndex,
      );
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
    if (awaitActivationReady != null) {
      final ready = await awaitActivationReady!();
      if (!ready || !_alive) return;
    }
    await controller.applyTune(
      nextTune,
      startImmediately: true,
      // Honor explicit track seeds including valid seed == 0; pure station cards allocate fresh seed.
      seedOverride: payload.isTrack ? (payload.seed & 0xFFFFFFFF) : null,
    );
  }
}
