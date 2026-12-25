import 'dart:convert';
import 'dart:io';

import 'package:bellbird/core/capabilities/model_capabilities.dart';
import 'package:bellbird/core/platform/bellbird_channels.dart';
import 'package:bellbird/core/platform/models/music_platform_models.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_voice_platform_bridge.dart';

Object? _decodeWire(Object? v) {
  if (v is Map) {
    if (v.length == 1 && v.containsKey(r'$bytes')) {
      return Uint8List.fromList((v[r'$bytes'] as List).cast<int>());
    }
    return v.map((k, val) => MapEntry(k.toString(), _decodeWire(val)));
  }
  return v is List ? v.map(_decodeWire).toList() : v;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  const codec = StandardMethodCodec();
  const eventChannels = [
    BellbirdChannels.engineInitEvents, BellbirdChannels.modelDownloadEvents,
    BellbirdChannels.musicEvents, BellbirdChannels.previewEvents, BellbirdChannels.voiceRecordingEvents,
  ];
  final file = ['test_contracts', 'app/test_contracts'].map((d) => File('$d/bridge_wire_contracts.json')).firstWhere((f) => f.existsSync());
  final contracts = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;
  Map<String, dynamic> wire(String k) => _decodeWire(contracts[k]) as Map<String, dynamic>;
  void mockTts(Map<String, Object?> map) => messenger.setMockMethodCallHandler(const MethodChannel(BellbirdChannels.tts), (c) async => map[c.method]);
  Future<void> emit(String ch, Object p) => messenger.handlePlatformMessage(ch, codec.encodeSuccessEnvelope(p), (_) {});

  tearDown(() {
    messenger.setMockMethodCallHandler(const MethodChannel(BellbirdChannels.tts), null);
    for (final ch in eventChannels) {
      messenger.setMockMethodCallHandler(MethodChannel(ch), null);
      messenger.setMockMessageHandler(ch, null);
    }
  });

  test('engine, startup, model store, and all 5 event channels round-trip non-default fields', () async {
    for (final ch in eventChannels) {
      messenger.setMockMethodCallHandler(MethodChannel(ch), (_) async => null);
    }
    final bridge = AndroidVoicePlatformBridge();
    final roleApi = RoleApi();
    mockTts({
      'getEngineStatus': wire('engine_status_tts'),
      'getStartupSnapshot': wire('startup_snapshot'),
      'listInstalledLocalModels': [wire('installed_local_model')],
      'getActiveModelDownload': wire('model_download_progress'),
    });
    final tts = await bridge.getEngineStatus();
    expect((tts.ready, tts.modality, tts.engineGeneration, tts.modelName, tts.modelSourceKey, tts.localFileStamp, tts.htpActive, tts.supportsStyleControl, tts.supportsVoiceCloning, tts.initState, tts.recovery, tts.isCrashLoopDeferred),
        (true, 'tts', 3, 'voxcpm2.qtts', 'bbpack:voxcpm2-v79:abcdef012345', 'stamp_01', true, true, true, 'READY', 'NONE', false));
    expect(tts.supportedLanguages, ['zh', 'en']);
    mockTts({'getEngineStatus': wire('engine_status_music')});
    final mus = await bridge.getEngineStatus();
    expect((mus.ready, mus.modality, mus.engineGeneration, mus.localFileStamp, mus.supportsStyleControl, mus.supportsVoiceCloning, mus.initState, mus.recovery, mus.isCrashLoopDeferred),
        (true, 'music', 4, 'stamp_02', false, false, 'DEFERRED', 'CRASH_LOOP', true));
    expect(mus.supportedLanguages, isEmpty);
    mockTts({'getStartupSnapshot': wire('startup_snapshot'), 'listInstalledLocalModels': [wire('installed_local_model')], 'getActiveModelDownload': wire('model_download_progress')});
    final s = await bridge.getStartupSnapshot();
    expect((s.appLanguage, s.readingSetup.enabled, s.readingSetup.opened, s.readingSetup.autoStart, s.paletteKey, s.title, s.lastModality, s.modelLabel),
        ('zh', true, true, true, 'warm_sand', 'Bellbird', ModelModality.tts, 'VoxCPM2'));
    final m = (await bridge.listInstalledLocalModels()).single;
    expect((m.fileName, m.sizeBytes, m.sourceKey, m.packId, m.modelId, m.modelFile, m.version, m.targetArch, m.hasAccel, m.minAppVersionCode, m.compatible, m.incompatibleReason, m.format),
        ('voxcpm2-v79', 1572864000, 'bbpack:voxcpm2-v79:abcdef012345', 'voxcpm2-v79', 'voxcpm2', 'voxcpm2.qtts', '1.0.0', 'v79', true, 42, false, 'abi_mismatch', 'bbpack'));
    final dl = (await bridge.getActiveModelDownload())!;
    expect((dl.isLocalImport, dl.sessionId, dl.stage, dl.progress, dl.currentFileIndex, dl.totalFiles, dl.requestId, dl.code, dl.initialized, dl.requiresRestart, dl.importedCount),
        (true, 'imp-001', ModelDownloadStage.copying, 0.5, 1, 2, 7, 'OK', true, true, 2));

    final errors = <FlutterErrorDetails>[];
    final prevOnError = FlutterError.onError;
    FlutterError.onError = errors.add;
    final initEvents = <EngineInitProgress>[], dlEvents = <ModelDownloadProgress>[], musicEvents = <MusicPlaybackEvent>[], previewEvents = <PreviewPlaybackEvent>[], recEvents = <VoiceRecordingEvent>[];
    try {
      final subs = [
        bridge.engineInitEvents.listen(initEvents.add), bridge.modelDownloadEvents.listen(dlEvents.add),
        bridge.musicEvents().listen(musicEvents.add), bridge.playbackEvents.listen(previewEvents.add),
        roleApi.recordingEvents.listen(recEvents.add),
      ];
      await emit(BellbirdChannels.engineInitEvents, wire('engine_init_progress'));
      await emit(BellbirdChannels.modelDownloadEvents, wire('model_download_progress'));
      await emit(BellbirdChannels.musicEvents, {...wire('music_state_snapshot'), 'eventSeq': 17});
      await emit(BellbirdChannels.musicEvents, wire('music_background_job_event'));
      await emit(BellbirdChannels.previewEvents, {'requestId': 9, 'playing': true, 'progress': 0.5, 'elapsedMs': 1200, 'totalMs': 2400, 'completed': false, 'amplitude': 0.4});
      await emit(BellbirdChannels.voiceRecordingEvents, {'state': 'recording', 'elapsedMs': 2500, 'maxDurationMs': 10000, 'rmsDb': -18.0, 'peak': 0.7, 'limitReached': true});
      for (final sub in subs) { await sub.cancel(); }
    } finally {
      FlutterError.onError = prevOnError;
    }
    expect((initEvents.single.stage, initEvents.single.modelName, initEvents.single.modality), (EngineInitStage.loadingEngine, 'voxcpm2.qtts', ModelModality.tts));
    expect(dlEvents.single.sessionId, 'imp-001');
    expect(musicEvents, hasLength(2));
    expect((musicEvents[0].productionJobEvent, musicEvents[0].eventSeq, musicEvents[0].segmentId), (false, 17, 'seg_001'));
    expect((musicEvents[1].productionJobEvent, musicEvents[1].productionJobId, musicEvents[1].productionProducedMs), (true, 'job_01', 6000));
    expect((previewEvents.single.requestId, previewEvents.single.playing, previewEvents.single.progress, previewEvents.single.elapsedMs, previewEvents.single.totalMs), (9, true, 0.5, 1200, 2400));
    expect((recEvents.single.state, recEvents.single.elapsedMs, recEvents.single.rmsDb, recEvents.single.peak, recEvents.single.limitReached), ('recording', 2500, -18.0, 0.7, true));
    expect(errors, isEmpty);
  });

  test('music DTOs, punch poster binary bytes, role catalog, and dual-key compat', () async {
    final punch = wire('punch_poster_encode_result');
    mockTts({
      'musicGetCapabilities': wire('music_capabilities'), 'musicGetState': wire('music_state_snapshot'),
      'musicGetSessionHistory': wire('music_session_history'), 'musicListFavorites': [wire('music_favorite')],
      'musicEncodePunchPoster': punch, 'listStylePresets': wire('role_catalog'),
    });
    final bridge = AndroidVoicePlatformBridge();
    final c = (await bridge.musicGetCapabilities())!;
    expect((c.capacity, c.windowFrames, c.windowOverlapFrames, c.windowStrideFrames, c.recommendedSegmentMs, c.maxDurationMs, c.promptMaxTokens, c.lyricsMaxTokens, c.textBudgetTokens, c.shortDitTextBudgetTokens, c.usesNpuDecoder, c.supportsIntraSongStreaming),
        (3072, 256, 16, 240, 29440, 115840, 256, 384, 510, 126, true, true));
    final st = (await bridge.musicGetState())!;
    expect((st.state, st.stage, st.stageCurrent, st.positionMs, st.durationMs, st.bufferedNext, st.bufferedMs, st.prebufferStage, st.amplitude, st.thermalLevel, st.npuReleased, st.renderComplete, st.seekableMs, st.rollingSessionId, st.rollingAccumulatedMs, st.rollingSegmentIndex, st.activeTrackSource, st.playbackInstanceId, st.activeContinuousRadio, st.stagedReplayState, st.stagedReplayTrackId, st.handoffTargetSegmentId, st.stagedReplayHandoff, st.error),
        (MusicPlaybackState.playing, MusicGenStage.renderingFlow, 2, 4500, 29440, true, 12000, MusicGenStage.decodingAudio, 0.65, 'moderate', true, true, 18000, 'roll_01', 30000, 2, 'cached', 9, true, 'failed', 'seg_003', 'seg_003', true, 'timeout'));
    expect(st.waveformPeaks, [0.1, 0.45, 0.8]);
    final job = MusicPlaybackEvent.fromMap(wire('music_background_job_event'));
    expect((job.productionJobEvent, job.productionJobId, job.productionJobState, job.productionSessionEpoch, job.productionCacheCommitted, job.productionProducedMs, job.reason, job.error, job.stage, job.stageCurrent, job.stageTotal),
        (true, 'job_01', 'failed', 5, true, 6000, 'thermal', 'oom', MusicGenStage.renderingFlow, 7, 18));
    final h = await bridge.musicGetSessionHistory();
    expect((h.lastTrackId, h.lastPositionMs, h.tracks.single.bpm, h.tracks.single.canonicalId, h.tracks.single.lyricRevision, h.tracks.single.stats.earlySkipCount), ('seg_001', 12000, 88, 'cid_0123456789abcdef', 2, 3));
    final fav = (await bridge.musicListFavorites()).single;
    expect((fav.id, fav.keyscale, fav.canonicalId, fav.lyricRevision, fav.stats.completeCount, fav.stats.replayCount), ('fav_001', 'A minor', 'cid_fedcba9876543210', 3, 3, 2));
    final enc = (await bridge.musicEncodePunchPoster({}))!;
    expect(enc.keys.toSet(), punch.keys.toSet());
    expect(enc['bits'], isA<Uint8List>());
    final fakeEnc = (await FakeVoicePlatformBridge().musicEncodePunchPoster({'isTrack': false, 'isRolling': false, 'usesBuiltinCaption': true, 'paletteIndex': 0, 'frequencyMhz': 96.5, 'bpm': 90, 'builtinStationIdx': 0, 'seed': 42, 'title': 'Test', 'stationName': '', 'caption': '', 'lyrics': ''}))!;
    expect(fakeEnc.keys.toSet(), punch.keys.toSet());
    expect(fakeEnc['bits'], isA<Uint8List>());
    final cat = (await RoleApi().load())!;
    expect((cat.activeId, cat.canImport, cat.canDesignAnchor, cat.baseSpeakerId, cat.voices.single.style?.prompt, cat.voices.single.style?.source, cat.voices.single.style?.custom, cat.voices.single.style?.designed),
        ('narrator', true, false, 'speaker_0', 'calm clear narration', 'src_1', true, true));
    expect((MusicPlaybackEvent.fromMap({'stagedReplaySegmentId': 'seg_a'}).stagedReplayTrackId, MusicPlaybackEvent.fromMap({'stagedReplayTrackId': 'seg_b'}).stagedReplayTrackId, MusicPlaybackEvent.fromMap({'continuousRadioMode': true}).activeContinuousRadio, MusicPlaybackEvent.fromMap({'activeContinuousRadio': false}).activeContinuousRadio),
        ('seg_a', 'seg_b', true, false));
  });
}
