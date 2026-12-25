import 'dart:async';

import 'package:flutter/services.dart';

import 'models/diagnostic_snapshot.dart';
import 'models/model_benchmark.dart';
import 'models/music_platform_models.dart';
import 'models/model_guide_info.dart';
import 'models/reading_setup.dart';
import 'bellbird_channels.dart';
import 'diagnostics_bridge_api.dart';
import 'engine_bridge_api.dart';
import 'model_store_bridge_api.dart';
import 'music_bridge_api.dart';
import 'tts_bridge_api.dart';
import 'voice_models.dart';

export 'diagnostics_bridge_api.dart';
export 'engine_bridge_api.dart';
export 'model_store_bridge_api.dart';
export 'music_bridge_api.dart';
export 'tts_bridge_api.dart';

/// Unified platform bridge facade composing the five domain APIs.
/// Injectable for clean widget tests.
abstract class VoicePlatformBridge
    implements
        EngineBridgeApi,
        ModelStoreBridgeApi,
        TtsBridgeApi,
        MusicBridgeApi,
        DiagnosticsBridgeApi {}

/// Android implementation of [VoicePlatformBridge] delegating to per-domain bridges.
class AndroidVoicePlatformBridge implements VoicePlatformBridge {
  AndroidVoicePlatformBridge({
    MethodChannel channel = const MethodChannel(BellbirdChannels.tts),
    EventChannel previewEventChannel = const EventChannel(
      BellbirdChannels.previewEvents,
    ),
    EventChannel modelDownloadEventChannel = const EventChannel(
      BellbirdChannels.modelDownloadEvents,
    ),
    EventChannel engineInitEventChannel = const EventChannel(
      BellbirdChannels.engineInitEvents,
    ),
    EventChannel musicEventChannel = const EventChannel(
      BellbirdChannels.musicEvents,
    ),
  }) : _engine = AndroidEngineBridge(
         channel: channel,
         engineInitEventChannel: engineInitEventChannel,
       ),
       _modelStore = AndroidModelStoreBridge(
         channel: channel,
         modelDownloadEventChannel: modelDownloadEventChannel,
       ),
       _tts = AndroidTtsBridge(
         channel: channel,
         previewEventChannel: previewEventChannel,
       ),
       _music = AndroidMusicBridge(
         channel: channel,
         musicEventChannel: musicEventChannel,
       ),
       _diagnostics = AndroidDiagnosticsBridge(channel: channel);

  final AndroidEngineBridge _engine;
  final AndroidModelStoreBridge _modelStore;
  final AndroidTtsBridge _tts;
  final AndroidMusicBridge _music;
  final AndroidDiagnosticsBridge _diagnostics;

  // --- EngineBridgeApi ---
  @override
  Future<StartupSnapshot> getStartupSnapshot() => _engine.getStartupSnapshot();
  @override
  Future<void> saveUiAppearance({
    required String paletteKey,
    String? title,
    String? modality,
    String? modelLabel,
  }) => _engine.saveUiAppearance(
    paletteKey: paletteKey,
    title: title,
    modality: modality,
    modelLabel: modelLabel,
  );
  @override
  Future<EngineStatus> getEngineStatus() => _engine.getEngineStatus();
  @override
  Future<EngineStatus> retryAfterCrashLoop() => _engine.retryAfterCrashLoop();
  @override
  Stream<EngineInitProgress> get engineInitEvents => _engine.engineInitEvents;
  @override
  Future<bool> openExternalUrl(String url) => _engine.openExternalUrl(url);
  @override
  Future<ReadingSetup> readingSetup() => _engine.readingSetup();
  @override
  Future<String> getAppLanguage() => _engine.getAppLanguage();
  @override
  Future<void> setAppLanguage(String language) =>
      _engine.setAppLanguage(language);
  @override
  Future<SettingsDestination> openTtsSettings({bool general = false}) =>
      _engine.openTtsSettings(general: general);
  @override
  Future<bool> openHyperOsBatterySettings() =>
      _engine.openHyperOsBatterySettings();
  @override
  Future<bool> openHyperOsAutoStartSettings() =>
      _engine.openHyperOsAutoStartSettings();

  // --- ModelStoreBridgeApi ---
  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() =>
      _modelStore.getDeviceModelGuideInfo();
  @override
  Future<String?> fetchModelCatalog({required String source}) =>
      _modelStore.fetchModelCatalog(source: source);
  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() =>
      _modelStore.listInstalledLocalModels();
  @override
  Future<ModelSelectResult> selectLocalModel({required String fileName}) =>
      _modelStore.selectLocalModel(fileName: fileName);
  @override
  Future<ModelDeleteResult> deleteLocalModel({required String fileName}) =>
      _modelStore.deleteLocalModel(fileName: fileName);
  @override
  Future<ModelTransferResult> downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    int? requestId,
  }) => _modelStore.downloadModel(
    url: url,
    fileName: fileName,
    expectedSha256: expectedSha256,
    expectedBytes: expectedBytes,
    requestId: requestId,
  );
  @override
  Future<ModelDownloadProgress?> getActiveModelDownload() =>
      _modelStore.getActiveModelDownload();
  @override
  Future<void> cancelModelDownload() => _modelStore.cancelModelDownload();
  @override
  Future<ModelImportResult> importModelFolder({String? sessionId}) =>
      _modelStore.importModelFolder(sessionId: sessionId);
  @override
  Future<ModelImportResult> importModelFile({
    String? sessionId,
    int? requestId,
  }) => _modelStore.importModelFile(sessionId: sessionId, requestId: requestId);
  @override
  Stream<ModelDownloadProgress> get modelDownloadEvents =>
      _modelStore.modelDownloadEvents;

  // --- TtsBridgeApi ---
  @override
  Future<List<VoiceItem>> listVoices() => _tts.listVoices();
  @override
  Future<String> getDefaultVoiceId() => _tts.getDefaultVoiceId();
  @override
  Future<void> setDefaultVoiceId(String voiceId) =>
      _tts.setDefaultVoiceId(voiceId);
  @override
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) => _tts.startPreview(
    requestId: requestId,
    controlPrompt: controlPrompt,
    voiceDesign: voiceDesign,
    voiceId: voiceId,
    text: text,
    speechRate: speechRate,
    startProgress: startProgress,
  );
  @override
  Future<void> stopPreview() => _tts.stopPreview();
  @override
  Stream<PreviewPlaybackEvent> get playbackEvents => _tts.playbackEvents;

  // --- MusicBridgeApi ---
  @override
  Stream<MusicPlaybackEvent> musicEvents() => _music.musicEvents();
  @override
  Future<void> musicWarmup({
    required String requestJson,
    required String presetId,
  }) => _music.musicWarmup(
    requestJson: requestJson,
    presetId: presetId,
  );
  @override
  Future<({bool ok, bool reloading, bool thermalBlocked})> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  }) => _music.musicStartSegment(
    requestJson: requestJson,
    segmentId: segmentId,
    presetId: presetId,
    seed: seed,
    lyricId: lyricId,
    lyricRevision: lyricRevision,
  );
  @override
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  }) => _music.musicPrebufferNext(
    requestJson: requestJson,
    segmentId: segmentId,
    presetId: presetId,
    seed: seed,
    lyricId: lyricId,
    lyricRevision: lyricRevision,
  );
  @override
  Future<({bool ok, String code, String jobId, String segmentId, int sessionEpoch})>
  musicRenderToCache({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
    String? jobId,
    int sessionEpoch = 0,
  }) => _music.musicRenderToCache(
    requestJson: requestJson,
    segmentId: segmentId,
    presetId: presetId,
    seed: seed,
    lyricId: lyricId,
    lyricRevision: lyricRevision,
    jobId: jobId,
    sessionEpoch: sessionEpoch,
  );
  @override
  Future<({bool ok, String code, bool cancelled})> musicCancelBackgroundJob({
    String? jobId,
    int minSessionEpoch = 0,
  }) => _music.musicCancelBackgroundJob(
    jobId: jobId,
    minSessionEpoch: minSessionEpoch,
  );
  @override
  Future<({bool ok, String code})> musicCrossfadeToNext({
    bool automatic = false,
  }) => _music.musicCrossfadeToNext(automatic: automatic);
  @override
  Future<bool> musicStageLocalNext({
    required String id,
    required String source,
    required String presetId,
    String transitionStyle = 'ALBUM_BREATHING_GAP',
  }) => _music.musicStageLocalNext(
    id: id,
    source: source,
    presetId: presetId,
    transitionStyle: transitionStyle,
  );
  @override
  Future<bool> musicRecordTrackFeedback({
    required String id,
    required String source,
    required String event,
  }) => _music.musicRecordTrackFeedback(
    id: id,
    source: source,
    event: event,
  );
  @override
  Future<void> musicPause() => _music.musicPause();
  @override
  Future<int?> musicResume() => _music.musicResume();
  @override
  Future<void> musicStop() => _music.musicStop();
  @override
  Future<MusicPlaybackEvent?> musicGetState() => _music.musicGetState();
  @override
  Future<MusicCapabilities?> musicGetCapabilities() =>
      _music.musicGetCapabilities();
  @override
  Future<bool> musicSeek(int positionMs) => _music.musicSeek(positionMs);
  @override
  Future<MusicSessionHistory> musicGetSessionHistory() =>
      _music.musicGetSessionHistory();
  @override
  Future<({bool ok, String code})> musicPlayCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool continuousRadio = false,
  }) => _music.musicPlayCachedTrack(
    id,
    startPositionMs: startPositionMs,
    continuousRadio: continuousRadio,
  );
  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicPromoteCachedToFavorite(String id) =>
      _music.musicPromoteCachedToFavorite(id);
  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
    int? lyricRevision,
    bool fullSegment = false,
    String? expectedSegmentId,
  }) => _music.musicSaveFavoriteWav(
    title: title,
    presetId: presetId,
    seed: seed,
    bpm: bpm,
    caption: caption,
    seconds: seconds,
    lyricId: lyricId,
    lyricRevision: lyricRevision,
    fullSegment: fullSegment,
    expectedSegmentId: expectedSegmentId,
  );
  @override
  Future<List<MusicFavorite>> musicListFavorites() =>
      _music.musicListFavorites();
  @override
  Future<bool> musicDeleteFavorite(String id) => _music.musicDeleteFavorite(id);
  @override
  Future<({bool ok, String code})> musicPlayFavorite(
    String id, {
    String? presetId,
    bool continuousRadio = false,
  }) => _music.musicPlayFavorite(
    id,
    presetId: presetId,
    continuousRadio: continuousRadio,
  );
  @override
  Future<String?> musicLoadStudioJson() => _music.musicLoadStudioJson();
  @override
  Future<bool> musicSaveStudioJson(String json) =>
      _music.musicSaveStudioJson(json);
  @override
  Future<({bool ok, String code})> musicSharePosterPng(
    Uint8List pngBytes, {
    String fileNameHint = 'bellbird_radio',
  }) => _music.musicSharePosterPng(pngBytes, fileNameHint: fileNameHint);
  @override
  Future<({bool ok, String code})> musicSavePosterToGallery(
    Uint8List pngBytes, {
    String displayName = 'bellbird_radio',
  }) => _music.musicSavePosterToGallery(pngBytes, displayName: displayName);
  @override
  Future<({bool ok, String code})> musicShareTrackWav({
    required String kind,
    required String id,
    required String displayTitle,
  }) => _music.musicShareTrackWav(kind: kind, id: id, displayTitle: displayTitle);
  @override
  Future<Map<String, dynamic>?> musicEncodePunchPoster(
    Map<String, Object?> payload,
  ) => _music.musicEncodePunchPoster(payload);
  @override
  Future<({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload})>
  musicPickAndDecodePoster() => _music.musicPickAndDecodePoster();

  // --- DiagnosticsBridgeApi ---
  @override
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot() =>
      _diagnostics.getDiagnosticSnapshot();
  @override
  Future<SelfCheckResult?> runSelfCheck() => _diagnostics.runSelfCheck();
  @override
  Future<bool?> exportSelfCheck(String runId) =>
      _diagnostics.exportSelfCheck(runId);
  @override
  Future<void> discardSelfCheck(String runId) =>
      _diagnostics.discardSelfCheck(runId);
  @override
  Future<ModelBenchmarkRunResult> runModelBenchmark() =>
      _diagnostics.runModelBenchmark();
  @override
  Future<Map<String, ModelBenchmarkRecord>> getModelBenchmarks() =>
      _diagnostics.getModelBenchmarks();
}
