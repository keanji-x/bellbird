import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:bellbird/core/capabilities/model_capabilities.dart';
import 'package:bellbird/core/platform/models/diagnostic_snapshot.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_punch_codec.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';

class FakeVoicePlatformBridge implements VoicePlatformBridge {
  /// Generic multi-speaker test catalog decoupled from any production model.
  static List<VoiceItem> sampleSpeakers() => [
    VoiceItem.fromJson(const {
      'voice_id': 'speaker_warm',
      'display_name': '温润女播音（文学 / 都市）',
      'language_tag': 'zh-CN',
      'preview_text': '那年秋天的风总是来得很轻，像一封迟迟没有寄出的旧信。',
    }),
    VoiceItem.fromJson(const {
      'voice_id': 'speaker_calm',
      'display_name': '沉稳男旁白（悬疑 / 历史）',
      'language_tag': 'zh-CN',
      'preview_text': '夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。',
    }),
    VoiceItem.fromJson(const {
      'voice_id': 'speaker_clear',
      'display_name': '清朗青年音（玄幻 / 轻小说）',
      'language_tag': 'zh-CN',
      'preview_text': '少年抬起头望向云海深处，剑鸣声在山谷间久久回荡。',
    }),
    VoiceItem.fromJson(const {
      'voice_id': 'speaker_en',
      'display_name': 'Studio English Narrator',
      'language_tag': 'en-US',
      'preview_text':
          'Across the quiet harbor, the first morning light touched the sails.',
    }),
  ];

  FakeVoicePlatformBridge({
    this.systemDefaultTts = false,
    this.defaultVoiceId = 'speaker_warm',
    this.appLanguage = 'system',
    this.autoPlay = true,
    this.initialization,
    this.voices,
    this.cachedPaletteKey,
    this.cachedTitle,
    this.cachedModality,
    this.cachedModelLabel,
    this.engineStatus = const EngineStatus(
      ready: true,
      modelName: 'model.qtts',
      supportsStyleControl: true,
      htpActive: true,
    ),
    this.deviceModelGuideInfo = const DeviceModelGuideInfo(
      socModel: 'SM8750',
      hardware: 'qcom',
      board: 'sun',
      displaySocCode: 'SM8750',
      chipNameZh: '骁龙 8 至尊版',
      chipNameEn: 'Snapdragon 8 Elite',
      targetTag: 'qnn:v79',
      hexagonArch: 'v79',
      supportTier: 'verified',
      recommendedPackFilename: '',
      downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v79',
      appVersionCode: 400,
    ),
  });

  bool? systemDefaultTts;
  bool autoStartAvailable = true;
  bool guideOpened = false;
  bool openedGeneral = false;
  SettingsDestination destination = SettingsDestination.tts;
  String defaultVoiceId;
  String appLanguage;
  String? cachedPaletteKey;
  String? cachedTitle;
  String? cachedModality;
  String? cachedModelLabel;
  int saveUiAppearanceCalls = 0;
  List<VoiceItem>? voices;
  EngineStatus engineStatus;
  DeviceModelGuideInfo deviceModelGuideInfo;
  bool openExternalUrlResult = true;
  final List<String> openedExternalUrls = <String>[];
  String? remoteCatalogJson;
  Future<String?> Function(String source)? onFetchModelCatalog;
  final List<String> fetchedCatalogSources = <String>[];
  List<InstalledLocalModel> installedLocalModels = const [];
  ModelSelectResult selectLocalModelResult = const ModelSelectResult(
    ok: true,
    code: 'OK',
    initialized: true,
    requiresRestart: false,
  );
  final List<String> selectedLocalModels = <String>[];
  ModelDeleteResult deleteLocalModelResult = const ModelDeleteResult(
    ok: true,
    code: 'OK',
  );
  final List<String> deletedLocalModels = <String>[];
  ModelTransferResult downloadModelResult = const ModelTransferResult(
    ok: false,
    code: 'UNSUPPORTED_FORMAT',
  );
  Future<ModelTransferResult> Function()? onDownloadModel;
  int downloadModelCalls = 0;
  String? lastDownloadUrl;
  String? lastDownloadFileName;
  String? lastDownloadSha256;
  int? lastDownloadExpectedBytes;
  int? lastDownloadRequestId;
  ModelDownloadProgress? activeModelDownload;
  int cancelModelDownloadCalls = 0;
  ModelImportResult importModelFolderResult = const ModelImportResult(
    ok: false,
    code: 'CANCELLED',
  );
  int importModelFolderCalls = 0;
  ModelImportResult importModelFileResult = const ModelImportResult(
    ok: false,
    code: 'CANCELLED',
  );
  int importModelFileCalls = 0;
  String? lastImportFileSessionId;
  int? lastImportFileRequestId;
  final StreamController<ModelDownloadProgress> downloadProgressController =
      StreamController<ModelDownloadProgress>.broadcast();
  final StreamController<EngineInitProgress> engineInitController =
      StreamController<EngineInitProgress>.broadcast();
  int engineStatusCalls = 0;
  int listVoicesCalls = 0;
  int diagnosticCalls = 0;
  SelfCheckVerdict? verdict;
  String? report = '## Bellbird diagnostics v2\n```text\nstreams=0\n```';
  Map<String, ModelBenchmarkRecord> modelBenchmarks = {};
  ModelBenchmarkRunResult? nextBenchmarkResult;
  Future<ModelBenchmarkRunResult> Function()? onRunModelBenchmark;
  int runModelBenchmarkCalls = 0;
  int getModelBenchmarksCalls = 0;

  @override
  Future<StartupSnapshot> getStartupSnapshot() async => StartupSnapshot(
    appLanguage: appLanguage,
    readingSetup: ReadingSetup(
      enabled: systemDefaultTts,
      opened: guideOpened,
      autoStart: autoStartAvailable,
    ),
    paletteKey: cachedPaletteKey,
    title: cachedTitle,
    lastModality: parseOptionalModality(cachedModality),
    modelLabel: cachedModelLabel,
  );

  @override
  Future<void> saveUiAppearance({
    required String paletteKey,
    String? title,
    String? modality,
    String? modelLabel,
  }) async {
    saveUiAppearanceCalls++;
    cachedPaletteKey = paletteKey;
    cachedTitle = title;
    cachedModality = modality;
    cachedModelLabel = modelLabel;
  }

  @override
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot() async {
    diagnosticCalls++;
    final text = report;
    return text == null ? null : DiagnosticSnapshot(text, verdict: verdict);
  }

  @override
  Future<SelfCheckResult?> runSelfCheck() async {
    final snapshot = await getDiagnosticSnapshot();
    return snapshot == null ? null : (snapshot: snapshot, exportId: '1');
  }

  @override
  Future<bool?> exportSelfCheck(String runId) async => true;

  @override
  Future<void> discardSelfCheck(String runId) async {}

  @override
  Future<ModelBenchmarkRunResult> runModelBenchmark() async {
    runModelBenchmarkCalls++;
    final handler = onRunModelBenchmark;
    final result = handler != null
        ? await handler()
        : (nextBenchmarkResult ??
              ModelBenchmarkRunResult(
                ok: true,
                code: 'OK',
                record: ModelBenchmarkRecord(
                  modelKey: ModelBenchmarkRecord.recordKey(
                    engineStatus.modelSourceKey,
                    engineStatus.modelName.isEmpty
                        ? 'model.qtts'
                        : engineStatus.modelName,
                  ),
                  modelName: engineStatus.modelName.isEmpty
                      ? 'model.qtts'
                      : engineStatus.modelName,
                  modelSourceKey: engineStatus.modelSourceKey,
                  rtf: 0.625,
                  firstPcmMs: 420,
                  htpActive: engineStatus.htpActive,
                  chipCode: deviceModelGuideInfo.displaySocCode,
                  hexagonArch: deviceModelGuideInfo.hexagonArch,
                  testedAtMs: 1700000000000,
                ),
              ));
    final rec = result.record;
    if (result.ok && rec != null) {
      modelBenchmarks = {...modelBenchmarks, rec.modelKey: rec};
    }
    return result;
  }

  @override
  Future<Map<String, ModelBenchmarkRecord>> getModelBenchmarks() async {
    getModelBenchmarksCalls++;
    return Map<String, ModelBenchmarkRecord>.unmodifiable(modelBenchmarks);
  }

  bool openedTtsSettings = false;
  bool openedBatterySettings = false;
  bool openedAutoStartSettings = false;

  String? lastPreviewVoiceId;
  String? lastPrompt;
  bool lastVoiceDesign = false;
  String? lastPreviewText;
  double? lastPreviewRate;
  double lastStart = 0;
  int stopCount = 0;
  int starts = 0;
  int lastRequest = 0;
  bool autoPlay;
  Future<void>? initialization;

  final StreamController<PreviewPlaybackEvent> controller =
      StreamController<PreviewPlaybackEvent>.broadcast();

  @override
  Future<EngineStatus> getEngineStatus() async {
    engineStatusCalls++;
    await initialization;
    return engineStatus;
  }

  int retryAfterCrashLoopCalls = 0;

  @override
  Future<EngineStatus> retryAfterCrashLoop() async {
    retryAfterCrashLoopCalls++;
    return engineStatus;
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async =>
      deviceModelGuideInfo;

  @override
  Future<String?> fetchModelCatalog({required String source}) async {
    fetchedCatalogSources.add(source);
    final handler = onFetchModelCatalog;
    if (handler != null) return handler(source);
    return remoteCatalogJson;
  }

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async =>
      installedLocalModels;

  @override
  Future<ModelSelectResult> selectLocalModel({required String fileName}) async {
    selectedLocalModels.add(fileName);
    return ModelSelectResult(
      ok: selectLocalModelResult.ok,
      code: selectLocalModelResult.code,
      selectedFileName: selectLocalModelResult.selectedFileName ?? fileName,
      initialized: selectLocalModelResult.initialized,
      requiresRestart: selectLocalModelResult.requiresRestart,
    );
  }

  @override
  Future<ModelDeleteResult> deleteLocalModel({required String fileName}) async {
    deletedLocalModels.add(fileName);
    if (deleteLocalModelResult.ok) {
      final removed = installedLocalModels
          .where((item) => item.fileName == fileName)
          .toList(growable: false);
      installedLocalModels = installedLocalModels
          .where((item) => item.fileName != fileName)
          .toList(growable: false);
      if (removed.isNotEmpty) {
        final next = Map<String, ModelBenchmarkRecord>.of(modelBenchmarks);
        for (final item in removed) {
          if (item.isBbpack) {
            final prefix = 'bbpack:${item.packId!}:';
            next.removeWhere((_, rec) => rec.modelSourceKey.startsWith(prefix));
          } else {
            next.remove(ModelBenchmarkRecord.recordKey('private_files', item.fileName));
          }
        }
        modelBenchmarks = next;
      }
    }
    return deleteLocalModelResult;
  }

  @override
  Future<ModelTransferResult> downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    int? requestId,
  }) async {
    downloadModelCalls++;
    lastDownloadUrl = url;
    lastDownloadFileName = fileName;
    lastDownloadSha256 = expectedSha256;
    lastDownloadExpectedBytes = expectedBytes;
    lastDownloadRequestId = requestId;
    final handler = onDownloadModel;
    if (handler != null) return handler();
    return downloadModelResult;
  }

  @override
  Future<ModelDownloadProgress?> getActiveModelDownload() async =>
      activeModelDownload;

  @override
  Future<void> cancelModelDownload() async {
    cancelModelDownloadCalls++;
  }

  String? lastImportSessionId;

  @override
  Future<ModelImportResult> importModelFolder({String? sessionId}) async {
    importModelFolderCalls++;
    lastImportSessionId = sessionId;
    return importModelFolderResult;
  }

  @override
  Future<ModelImportResult> importModelFile({
    String? sessionId,
    int? requestId,
  }) async {
    importModelFileCalls++;
    lastImportFileSessionId = sessionId;
    lastImportFileRequestId = requestId;
    return importModelFileResult;
  }

  @override
  Stream<ModelDownloadProgress> get modelDownloadEvents =>
      downloadProgressController.stream;

  void emitEngineInitProgress(
    EngineInitStage stage, {
    String modelName = '',
    ModelModality? modality,
    bool modalityUnknown = false,
  }) {
    engineInitController.add(
      EngineInitProgress(
        stage: stage,
        modelName: modelName,
        modality: modality,
        modalityUnknown: modalityUnknown,
      ),
    );
  }

  @override
  Stream<EngineInitProgress> get engineInitEvents =>
      engineInitController.stream;

  @override
  Future<bool> openExternalUrl(String url) async {
    openedExternalUrls.add(url);
    return openExternalUrlResult;
  }

  @override
  Future<List<VoiceItem>> listVoices() async {
    listVoicesCalls++;
    return voices ?? sampleSpeakers();
  }

  @override
  Future<ReadingSetup> readingSetup() async => ReadingSetup(
    enabled: systemDefaultTts,
    opened: guideOpened,
    autoStart: autoStartAvailable,
  );

  @override
  Future<String> getDefaultVoiceId() async => defaultVoiceId;

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    defaultVoiceId = voiceId;
  }

  @override
  Future<String> getAppLanguage() async => appLanguage;

  @override
  Future<void> setAppLanguage(String language) async {
    appLanguage = language;
  }

  @override
  Future<SettingsDestination> openTtsSettings({bool general = false}) async {
    openedTtsSettings = true;
    openedGeneral = general;
    if (destination == SettingsDestination.tts ||
        destination == SettingsDestination.general) {
      guideOpened = true;
    }
    return destination;
  }

  @override
  Future<bool> openHyperOsBatterySettings() async {
    openedBatterySettings = true;
    return true;
  }

  @override
  Future<bool> openHyperOsAutoStartSettings() async {
    openedAutoStartSettings = true;
    return true;
  }

  @override
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    lastStart = startProgress;
    lastPreviewVoiceId = voiceId;
    lastPrompt = controlPrompt;
    lastVoiceDesign = voiceDesign;
    lastPreviewText = text;
    lastPreviewRate = speechRate;
    starts++;
    lastRequest = requestId;
    if (autoPlay) emit();
  }

  void emit({
    bool failed = false,
    bool completed = false,
    int? request,
    bool stopped = false,
    bool? htpActive,
  }) {
    controller.add(
      PreviewPlaybackEvent(
        requestId: request ?? lastRequest,
        playing: !failed && !completed && !stopped,
        failed: failed,
        htpActive: htpActive,
        progress: stopped ? -1 : lastStart,
        elapsedMs: 0,
        totalMs: 12000,
        completed: completed,
        amplitude: 0.45,
      ),
    );
  }

  @override
  Future<void> stopPreview() async {
    stopCount++;
    emit(stopped: true);
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents => controller.stream;

  // --- Controllable Infinity FM music radio fakes ---
  final StreamController<MusicPlaybackEvent> musicEventsController =
      StreamController<MusicPlaybackEvent>.broadcast();
  final List<({String requestJson, String presetId})> musicWarmupCalls = [];
  Future<void> Function(String requestJson, String presetId)? onMusicWarmup;
  final List<({String requestJson, String segmentId, String presetId, int seed})>
  musicStartCalls = [];
  final List<String?> musicStartLyricIds = [];
  final List<
    ({
      String requestJson,
      String segmentId,
      String presetId,
      int seed,
      String? lyricId,
      int? lyricRevision,
      String jobId,
      int sessionEpoch,
    })
  >
  musicRenderToCacheCalls = [];
  final List<({String? jobId, int minSessionEpoch})>
  musicCancelBackgroundJobCalls = [];
  bool musicRenderToCacheResult = true;
  final List<({String requestJson, String segmentId, String presetId, int seed})>
  musicPrebufferCalls = [];
  final List<String?> musicPrebufferLyricIds = [];
  final List<String> musicDeletedFavoriteIds = [];
  final List<String> musicPlayedFavoriteIds = [];
  final List<({String id, String? presetId, bool continuousRadio})>
  musicPlayedFavoriteDetails = [];
  int musicCrossfadeCount = 0;
  final List<bool> musicCrossfadeAutomaticCalls = [];
  final List<
    ({String id, String source, String presetId, String transitionStyle})
  >
  musicStageLocalNextCalls = [];
  bool musicStageLocalNextResult = true;
  final List<({String id, String source, String event})> musicFeedbackCalls =
      [];
  int musicPauseCount = 0;
  int musicResumeCount = 0;
  int? musicResumeEventSeq;
  int musicStopCount = 0;
  int musicSaveFavoriteCount = 0;
  ({bool ok, bool reloading, bool thermalBlocked}) musicStartResult =
      (ok: true, reloading: false, thermalBlocked: false);
  bool musicPrebufferResult = true;
  ({bool ok, String code}) musicCrossfadeResult = (ok: true, code: 'OK');
  Completer<({bool ok, String code})>? musicCrossfadeGate;
  ({bool ok, String code}) musicPlayFavoriteResult = (ok: true, code: 'OK');
  bool musicSaveFavoriteOk = true;
  String musicSaveFavoriteCode = 'OK';
  Completer<void>? musicSaveFavoriteGate;
  Completer<({bool ok, bool reloading, bool thermalBlocked})>? musicStartGate;
  Completer<bool>? musicPrebufferGate;
  Completer<({bool ok, String code})>? musicPlayFavoriteGate;
  Completer<int?>? musicResumeGate;
  MusicPlaybackEvent? musicState;
  List<MusicFavorite> musicFavorites = [];
  String? musicStudioJson;
  int musicSaveStudioCalls = 0;
  int musicSharePosterCalls = 0;
  int musicSavePosterCalls = 0;
  int musicShareWavCalls = 0;
  ({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload})
  musicPickPosterResult = (
    ok: false,
    code: 'CANCELLED',
    tier: null,
    rotationDeg: null,
    payload: null,
  );

  void emitMusicEvent(MusicPlaybackEvent event) {
    musicState = event;
    musicEventsController.add(event);
  }

  @override
  Stream<MusicPlaybackEvent> musicEvents() => musicEventsController.stream;

  @override
  Future<void> musicWarmup({
    required String requestJson,
    required String presetId,
  }) {
    musicWarmupCalls.add((requestJson: requestJson, presetId: presetId));
    final handler = onMusicWarmup;
    if (handler != null) {
      return handler(requestJson, presetId);
    }
    return Future<void>.value();
  }

  @override
  Future<({bool ok, bool reloading, bool thermalBlocked})> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  }) async {
    musicStartCalls.add((
      requestJson: requestJson,
      segmentId: segmentId,
      presetId: presetId,
      seed: seed,
    ));
    musicStartLyricIds.add(lyricId);
    final gate = musicStartGate;
    if (gate != null) return gate.future;
    return musicStartResult;
  }

  @override
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  }) async {
    musicPrebufferCalls.add((
      requestJson: requestJson,
      segmentId: segmentId,
      presetId: presetId,
      seed: seed,
    ));
    musicPrebufferLyricIds.add(lyricId);
    final gate = musicPrebufferGate;
    if (gate != null) return gate.future;
    return musicPrebufferResult;
  }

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
  }) async {
    final resolvedJobId = jobId ?? 'fake_job_${musicRenderToCacheCalls.length + 1}';
    musicRenderToCacheCalls.add((
      requestJson: requestJson,
      segmentId: segmentId,
      presetId: presetId,
      seed: seed,
      lyricId: lyricId,
      lyricRevision: lyricRevision,
      jobId: resolvedJobId,
      sessionEpoch: sessionEpoch,
    ));
    return (
      ok: musicRenderToCacheResult,
      code: musicRenderToCacheResult ? 'OK' : 'BUSY',
      jobId: musicRenderToCacheResult ? resolvedJobId : '',
      segmentId: musicRenderToCacheResult ? segmentId : '',
      sessionEpoch: sessionEpoch,
    );
  }

  @override
  Future<({bool ok, String code, bool cancelled})> musicCancelBackgroundJob({
    String? jobId,
    int minSessionEpoch = 0,
  }) async {
    musicCancelBackgroundJobCalls.add((
      jobId: jobId,
      minSessionEpoch: minSessionEpoch,
    ));
    return (ok: true, code: 'OK', cancelled: false);
  }

  @override
  Future<({bool ok, String code})> musicCrossfadeToNext({
    bool automatic = false,
  }) async {
    musicCrossfadeCount++;
    musicCrossfadeAutomaticCalls.add(automatic);
    final gate = musicCrossfadeGate;
    if (gate != null) return gate.future;
    return musicCrossfadeResult;
  }

  @override
  Future<bool> musicStageLocalNext({
    required String id,
    required String source,
    required String presetId,
    String transitionStyle = 'ALBUM_BREATHING_GAP',
  }) async {
    musicStageLocalNextCalls.add((
      id: id,
      source: source,
      presetId: presetId,
      transitionStyle: transitionStyle,
    ));
    return musicStageLocalNextResult;
  }

  @override
  Future<bool> musicRecordTrackFeedback({
    required String id,
    required String source,
    required String event,
  }) async {
    musicFeedbackCalls.add((id: id, source: source, event: event));
    return true;
  }

  @override
  Future<void> musicPause() async {
    musicPauseCount++;
  }

  @override
  Future<int?> musicResume() async {
    musicResumeCount++;
    final gate = musicResumeGate;
    if (gate != null) return gate.future;
    return musicResumeEventSeq;
  }

  @override
  Future<void> musicStop() async {
    musicStopCount++;
  }

  Completer<MusicPlaybackEvent?>? musicGetStateCompleter;
  MusicCapabilities? musicCapabilities;
  final List<bool> musicSaveFavoriteFullSegments = <bool>[];

  @override
  Future<MusicPlaybackEvent?> musicGetState() async {
    final c = musicGetStateCompleter;
    if (c != null) return c.future;
    return musicState;
  }

  @override
  Future<MusicCapabilities?> musicGetCapabilities() async => musicCapabilities;

  List<int> musicSeekCalls = [];
  MusicSessionHistory musicSessionHistory = const MusicSessionHistory();
  Future<MusicSessionHistory> Function()? musicGetSessionHistoryOverride;
  List<({String id, int startPositionMs})> musicPlayedCachedTracks = [];
  List<String> musicPromotedCachedIds = [];
  Completer<({bool ok, String code})>? musicPlayCachedCompleter;

  @override
  Future<bool> musicSeek(int positionMs) async {
    musicSeekCalls.add(positionMs);
    return true;
  }

  @override
  Future<MusicSessionHistory> musicGetSessionHistory() async {
    final override = musicGetSessionHistoryOverride;
    if (override != null) return override();
    return musicSessionHistory;
  }

  @override
  Future<({bool ok, String code})> musicPlayCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool continuousRadio = false,
  }) async {
    musicPlayedCachedTracks.add((id: id, startPositionMs: startPositionMs));
    final pending = musicPlayCachedCompleter;
    if (pending != null) {
      return pending.future;
    }
    final exists = musicSessionHistory.tracks.any((t) => t.id == id);
    return (ok: exists, code: exists ? 'OK' : 'NOT_FOUND');
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicPromoteCachedToFavorite(String id) async {
    musicPromotedCachedIds.add(id);
    final match = musicSessionHistory.tracks
        .where((t) => t.id == id)
        .firstOrNull;
    if (match == null) {
      return (ok: false, code: 'NOT_FOUND', favorite: null);
    }
    final fav = MusicFavorite(
      id: 'fav_promoted_$id',
      title: match.title,
      presetId: match.presetId,
      seed: match.seed,
      bpm: match.bpm,
      caption: match.caption,
      durationMs: match.durationMs,
      sizeBytes: match.sizeBytes,
      createdAtMs: match.createdAtMs,
      lyricId: match.lyricId,
    );
    musicFavorites = [fav, ...musicFavorites];
    return (ok: true, code: 'OK', favorite: fav);
  }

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
  }) async {
    musicSaveFavoriteCount++;
    musicSaveFavoriteFullSegments.add(fullSegment);
    final gate = musicSaveFavoriteGate;
    if (gate != null) await gate.future;
    if (!musicSaveFavoriteOk) {
      return (ok: false, code: musicSaveFavoriteCode, favorite: null);
    }
    final fav = MusicFavorite(
      id: 'fav_$musicSaveFavoriteCount',
      title: title,
      presetId: presetId,
      seed: seed,
      bpm: bpm,
      caption: caption,
      durationMs: seconds * 1000,
      sizeBytes: seconds * 48000 * 4 + 44,
      createdAtMs: 1700000000000 + musicSaveFavoriteCount,
      lyricId: lyricId,
      lyricRevision: lyricId != null ? lyricRevision : null,
    );
    musicFavorites = [fav, ...musicFavorites];
    return (ok: true, code: 'OK', favorite: fav);
  }

  Completer<List<MusicFavorite>>? musicListFavoritesCompleter;

  @override
  Future<List<MusicFavorite>> musicListFavorites() async {
    final c = musicListFavoritesCompleter;
    if (c != null) return c.future;
    return List<MusicFavorite>.unmodifiable(musicFavorites);
  }

  @override
  Future<bool> musicDeleteFavorite(String id) async {
    musicDeletedFavoriteIds.add(id);
    final before = musicFavorites.length;
    musicFavorites = musicFavorites.where((f) => f.id != id).toList();
    return musicFavorites.length != before;
  }

  @override
  Future<({bool ok, String code})> musicPlayFavorite(
    String id, {
    String? presetId,
    bool continuousRadio = false,
  }) async {
    musicPlayedFavoriteIds.add(id);
    musicPlayedFavoriteDetails.add((
      id: id,
      presetId: presetId,
      continuousRadio: continuousRadio,
    ));
    final gate = musicPlayFavoriteGate;
    if (gate != null) return gate.future;
    return musicPlayFavoriteResult;
  }

  @override
  Future<String?> musicLoadStudioJson() async => musicStudioJson;

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    musicSaveStudioCalls++;
    musicStudioJson = json;
    return true;
  }

  @override
  Future<({bool ok, String code})> musicSharePosterPng(
    Uint8List pngBytes, {
    String fileNameHint = 'bellbird_radio',
  }) async {
    musicSharePosterCalls++;
    return (ok: true, code: 'OK');
  }

  @override
  Future<({bool ok, String code})> musicSavePosterToGallery(
    Uint8List pngBytes, {
    String displayName = 'bellbird_radio',
  }) async {
    musicSavePosterCalls++;
    return (ok: true, code: 'OK');
  }

  @override
  Future<({bool ok, String code})> musicShareTrackWav({
    required String kind,
    required String id,
    required String displayTitle,
  }) async {
    musicShareWavCalls++;
    return (ok: true, code: 'OK');
  }

  Future<Map<String, dynamic>?> Function(Map<String, Object?> payload)?
  onMusicEncodePunchPoster;

  @override
  Future<Map<String, dynamic>?> musicEncodePunchPoster(
    Map<String, Object?> payload,
  ) async {
    final hook = onMusicEncodePunchPoster;
    if (hook != null) return hook(payload);
    return _stubEncodePunchPoster(payload);
  }

  Map<String, dynamic> _stubEncodePunchPoster(Map<String, Object?> raw) {
    final isTrack = raw['isTrack'];
    final isRolling = raw['isRolling'];
    final usesBuiltinCaption = raw['usesBuiltinCaption'];
    final paletteIndex = raw['paletteIndex'];
    final frequencyMhz = raw['frequencyMhz'];
    final bpm = raw['bpm'];
    final builtinStationIdx = raw['builtinStationIdx'];
    final seed = raw['seed'];
    final title = raw['title'];
    final stationName = raw['stationName'];
    final caption = raw['caption'];
    final lyrics = raw['lyrics'];
    if (isTrack is! bool ||
        isRolling is! bool ||
        usesBuiltinCaption is! bool ||
        paletteIndex is! int ||
        frequencyMhz is! num ||
        !frequencyMhz.isFinite ||
        bpm is! int ||
        builtinStationIdx is! int ||
        seed is! int ||
        seed < 0 ||
        seed > 0xFFFFFFFF ||
        title is! String ||
        stationName is! String ||
        caption is! String ||
        lyrics is! String) {
      return {'ok': false, 'reason': 'invalidPayload'};
    }
    final validBuiltinIdx =
        builtinStationIdx >= 0 &&
            builtinStationIdx <= BraunPunchCodec.maxBuiltinStationIdx
        ? builtinStationIdx
        : BraunPunchCodec.customStationIdx;
    if (usesBuiltinCaption &&
        validBuiltinIdx == BraunPunchCodec.customStationIdx) {
      return {'ok': false, 'reason': 'invalidPayload'};
    }

    final cleanTitle = title.trim();
    final cleanStationName = usesBuiltinCaption ? '' : stationName.trim();
    final cleanCaption = usesBuiltinCaption ? '' : caption.trim();
    final cleanLyrics = lyrics.trim();

    bool canFitWithoutLyrics() =>
        cleanLyrics.isNotEmpty &&
        _stubEncodePunchPoster({
          ...raw,
          'isTrack': false,
          'lyrics': '',
        })['ok'] ==
            true;

    final fieldLimits = [
      ('title', cleanTitle, BraunPunchCodec.maxTitleChars),
      ('stationName', cleanStationName, BraunPunchCodec.maxStationNameChars),
      ('caption', cleanCaption, BraunPunchCodec.maxCaptionChars),
      ('lyrics', cleanLyrics, BraunPunchCodec.maxLyricsChars),
    ];
    for (final (name, value, maxChars) in fieldLimits) {
      if (value.length > maxChars) {
        return {
          'ok': false,
          'reason': 'fieldTooLong',
          'fieldName': name,
          'requiredBytes': value.length,
          'maxBytes': maxChars,
          'canFitWithoutLyrics': canFitWithoutLyrics(),
        };
      }
    }

    final byteCount =
        8 +
        utf8
            .encode('$cleanTitle\u0000$cleanStationName\u0000$cleanCaption\u0000$cleanLyrics')
            .length;
    PunchTier? tier;
    for (final candidate in PunchTier.all) {
      if (byteCount <= candidate.maxPayloadBytes) {
        tier = candidate;
        break;
      }
    }
    if (tier == null) {
      return {
        'ok': false,
        'reason': 'compressedTooLarge',
        'fieldName': null,
        'requiredBytes': byteCount,
        'maxBytes': PunchTier.t2.maxPayloadBytes,
        'canFitWithoutLyrics': canFitWithoutLyrics(),
      };
    }

    final bits = Uint8List(tier.cols * tier.rows);
    for (var y = 0; y < tier.rows; y++) {
      for (var x = 0; x < tier.cols; x++) {
        if (!tier.isAnchorCell(x, y)) {
          bits[y * tier.cols + x] = (x + y) & 1;
        }
      }
    }
    return {
      'ok': true,
      'tierId': tier.id,
      'bits': bits,
      'payloadBytes': byteCount,
      'isDeflated': false,
    };
  }
  Future<
    ({
      bool ok,
      String code,
      int? tier,
      int? rotationDeg,
      Map<String, Object?>? payload,
    })
  >
  Function()?
  onPickAndDecodePoster;

  @override
  Future<({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload})>
  musicPickAndDecodePoster() async {
    final hook = onPickAndDecodePoster;
    if (hook != null) return hook();
    return musicPickPosterResult;
  }
}
