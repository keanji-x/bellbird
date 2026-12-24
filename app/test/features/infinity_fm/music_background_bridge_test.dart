import 'package:bellbird/core/platform/bellbird_channels.dart';
import 'package:bellbird/core/platform/models/music_platform_models.dart';
import 'package:bellbird/core/platform/music_bridge_api.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../fake_voice_platform_bridge.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('AndroidMusicBridge validates renderToCache, cancelBackgroundJob, and expectedSegmentId', () async {
    const ch = MethodChannel(BellbirdChannels.tts);
    final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    final calls = <MethodCall>[];
    Object? reply;
    addTearDown(() => messenger.setMockMethodCallHandler(ch, null));
    messenger.setMockMethodCallHandler(ch, (call) async {
      calls.add(call);
      return reply;
    });
    final bridge = AndroidMusicBridge(channel: ch);

    reply = {'ok': true, 'code': 'OK', 'jobId': 'j1', 'segmentId': 's1', 'sessionEpoch': 2};
    final started = await bridge.musicRenderToCache(requestJson: '{}', segmentId: 's1', presetId: 'p', seed: 1, sessionEpoch: 2);
    expect(started.ok, isTrue);
    expect(started.jobId, 'j1');
    expect(calls.last.arguments['sessionEpoch'], 2);

    // Malformed ok: true responses downgrade to INVALID_RESPONSE.
    reply = {'ok': true, 'code': 'OK', 'jobId': '', 'segmentId': 's1', 'sessionEpoch': 0};
    expect((await bridge.musicRenderToCache(requestJson: '{}', segmentId: 's1', presetId: 'p', seed: 1)).code, 'INVALID_RESPONSE');
    reply = {'ok': true, 'code': 'OK', 'cancelled': 'yes'};
    expect((await bridge.musicCancelBackgroundJob(jobId: 'j1', minSessionEpoch: 3)).code, 'INVALID_RESPONSE');
    reply = 'not-a-map';
    expect((await bridge.musicCancelBackgroundJob()).code, 'NO_RESULT');

    // R9: negative sessionEpoch rejected locally without invoking platform channel.
    final prevCalls = calls.length;
    expect((await bridge.musicRenderToCache(requestJson: '{}', segmentId: 's1', presetId: 'p', seed: 1, sessionEpoch: -1)).code, 'INVALID_REQUEST');
    expect(calls.length, prevCalls);
    // R4: explicit blank expectedSegmentId must be forwarded (not silently omitted).
    reply = {'ok': false, 'code': 'INVALID_TARGET'};
    expect((await bridge.musicSaveFavoriteWav(title: 'T', presetId: 'p', seed: 1, caption: 'c', expectedSegmentId: '')).code, 'INVALID_TARGET');
    expect(calls.last.arguments['expectedSegmentId'], '');

    // Non-string nested favorite.id must not throw TypeError and must downgrade ok: true.
    reply = {'ok': true, 'code': 'OK', 'favorite': {'id': 42, 'title': 99, 'seed': 1, 'durationMs': 1, 'sizeBytes': 1, 'createdAtMs': 1}};
    final favRes = await bridge.musicSaveFavoriteWav(
      title: 'T', presetId: 'p', seed: 1, caption: 'c', expectedSegmentId: 'seg_target',
    );
    expect(calls.last.arguments['expectedSegmentId'], 'seg_target');
    expect(favRes.ok, isFalse);
    expect(favRes.code, 'INVALID_RESPONSE');
    expect(MusicFavorite.fromMap({'id': 42}).id, isEmpty);
  });

  test('productionJobEvent never resets active playback in MusicRadioController', () async {
    final fake = FakeVoicePlatformBridge();
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    fake.emitMusicEvent(const MusicPlaybackEvent(
      state: MusicPlaybackState.playing, segmentId: 'seg_1', presetId: 'lofi_piano', positionMs: 5000, durationMs: 29440,
    ));
    await Future<void>.delayed(Duration.zero);
    expect(ctrl.isPlaying, isTrue);

    fake.emitMusicEvent(MusicPlaybackEvent.fromMap({
      'productionJobEvent': true, 'productionJobId': 'j1', 'segmentId': 'seg_bg',
      'productionJobState': 'cached', 'productionSessionEpoch': 1, 'productionCacheCommitted': true,
      'productionProducedMs': 29440, 'state': 'idle',
    }));
    await Future<void>.delayed(Duration.zero);
    expect(ctrl.isPlaying, isTrue);
    expect(ctrl.segmentId, 'seg_1');
  });
}
