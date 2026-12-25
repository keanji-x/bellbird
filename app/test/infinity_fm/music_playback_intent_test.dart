import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

class _GatedStartBridge extends FakeVoicePlatformBridge {
  _GatedStartBridge() : super(voices: const []);

  Completer<({bool ok, bool reloading, bool thermalBlocked})>? startGate;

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
    return startGate != null ? startGate!.future : musicStartResult;
  }
}

void main() {
  test('MusicPlaybackIntent enforces compile-time mutual exclusion', () {
    const free = FreeRadioIntent();
    expect(free.mode, MusicPlaybackMode.radio);
    expect(free.explicitInstrumental, isFalse);
    expect(free.pinnedLyricId, isNull);
    expect(free.lockedTrackCompleted, isFalse);
    expect(free.withQueuedLyric('l1').queuedNextLyricId, 'l1');
    expect(free.withQueuedLyric('l1').withoutQueuedLyric().queuedNextLyricId, isNull);
    expect(free.withContinueRadio(true).continueRadioAfterCurrentTrack, isTrue);

    const inst = FreeRadioIntent.instrumental();
    expect(inst.mode, MusicPlaybackMode.radio);
    expect(inst.explicitInstrumental, isTrue);
    expect(inst.queuedNextLyricId, isNull);
    expect(inst.withQueuedLyric('l1').queuedNextLyricId, isNull);

    const locked = LockedLyricIntent(lyricId: 'l1');
    expect(locked.mode, MusicPlaybackMode.lockedOneShot);
    expect(locked.pinnedLyricId, 'l1');
    expect(locked.queuedNextLyricId, isNull);
    expect(locked.explicitInstrumental, isFalse);
    expect(locked.continueRadioAfterCurrentTrack, isFalse);
    expect(locked.withCompleted(true).lockedTrackCompleted, isTrue);

    const preview = LocalPreviewIntent();
    expect(preview.mode, MusicPlaybackMode.localPreview);
    expect(preview.pinnedLyricId, isNull);
    expect(preview.queuedNextLyricId, isNull);
    expect(preview.explicitInstrumental, isFalse);
    expect(preview.continueRadioAfterCurrentTrack, isFalse);
  });

  test('unlocked singLyricImmediately keeps _tune clean, alternates, auto-promotes, and gates mid-IPC lock', () async {
    final bridge = _GatedStartBridge()
      ..musicSessionHistory = const MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'inst_1',
            title: 'inst_1',
            presetId: 'lofi_piano',
            seed: 9,
            caption: 'warm',
            durationMs: 29440,
            sizeBytes: 5800000,
            createdAtMs: 100,
          ),
        ],
      );
    final ctrl = MusicRadioController(
      bridge: bridge,
      scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
    );
    addTearDown(ctrl.dispose);
    await ctrl.activate();

    final draft = (await ctrl.saveLyricDraft(title: '夜行', rawLyrics: '[verse]\n晚风吹过街角'))!;
    bridge.startGate = Completer<({bool ok, bool reloading, bool thermalBlocked})>();
    final singFut = ctrl.singLyricImmediately(draft.id);
    await pumpEventQueue();

    // Mid-IPC: lock tap is ignored while _startingOpGen != null.
    await ctrl.setCurrentLyricLockInPlace(true);
    expect(ctrl.playbackMode, MusicPlaybackMode.radio);
    expect(ctrl.pinnedLyricId, isNull);

    bridge.startGate!.complete((ok: true, reloading: false, thermalBlocked: false));
    bridge.startGate = null;
    await singFut;

    expect(ctrl.playbackMode, MusicPlaybackMode.radio);
    expect(ctrl.pinnedLyricId, isNull);
    expect(ctrl.tune.activeLyricId, isNull);
    expect(ctrl.tune.customLyrics, isNull);
    expect(ctrl.activeTrackLyrics, contains('晚风吹过街角'));
    expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isTrue);
    expect((jsonDecode(bridge.musicStartCalls.last.requestJson) as Map)['lyrics'], contains('晚风吹过街角'));

    // Next background turn alternates to instrumental (no sticky lyric).
    bridge.emitMusicEvent(MusicPlaybackEvent(
      state: MusicPlaybackState.playing,
      segmentId: ctrl.segmentId,
      presetId: 'lofi_piano',
      positionMs: 1000,
      durationMs: 48640,
      seekableMs: 48640,
      npuReleased: true,
      eventSeq: 1,
    ));
    await pumpEventQueue();
    expect(bridge.musicRenderToCacheCalls, isNotEmpty);
    expect(bridge.musicRenderToCacheCalls.last.lyricId, isNull);

    // Once IPC settled, lock in-place succeeds cleanly.
    await ctrl.setCurrentLyricLockInPlace(true);
    expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
    expect(ctrl.pinnedLyricId, draft.id);
  });

  test('singLyricImmediately(lock: true) preserves lock across station/BPM edits', () async {
    final bridge = FakeVoicePlatformBridge(voices: const []);
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();

    final draft = (await ctrl.saveLyricDraft(title: '锁定编辑', rawLyrics: '[verse]\n保持锁定'))!;
    await ctrl.lockLyric(draft.id, startImmediately: true);
    await ctrl.singLyricImmediately(
      draft.id,
      tune: ctrl.tune.copyWith(presetId: 'city_pop', bpm: 118),
      lock: true,
    );
    expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
    expect(ctrl.pinnedLyricId, draft.id);
    expect(ctrl.tune.presetId, 'city_pop');
    expect(ctrl.tune.effectiveBpm, 118);
  });

  test('critical thermal fails fast on singLyricImmediately (pre-open & native, lock false & true) with no retry or leak', () async {
    for (final lock in [false, true]) {
      final b1 = FakeVoicePlatformBridge(voices: const []);
      final c1 = MusicRadioController(bridge: b1);
      addTearDown(c1.dispose);
      await c1.activate();
      final d1 = (await c1.saveLyricDraft(title: 'PreCrit_$lock', rawLyrics: '[verse]\nHot pre'))!;
      b1.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'critical', eventSeq: 1));
      await pumpEventQueue();
      await c1.singLyricImmediately(d1.id, lock: lock);
      expect(b1.musicStartCalls, isEmpty, reason: 'pre-open lock=$lock');
      expect([c1.state, c1.thermalLevel, c1.pendingStartAfterCooldown], [MusicPlaybackState.idle, 'critical', false], reason: 'pre-open lock=$lock');
      expect([c1.playbackMode, c1.pinnedLyricId, c1.tune.activeLyricId, c1.tune.customLyrics, c1.activeTrackLyrics], [MusicPlaybackMode.radio, isNull, isNull, isNull, isNull], reason: 'pre-open lock=$lock');
      expect(c1.studio.lyricById(d1.id)?.inRadioPool, isFalse, reason: 'pre-open lock=$lock');
      b1.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'normal', eventSeq: 2));
      await pumpEventQueue();
      expect(b1.musicStartCalls, isEmpty, reason: 'pre-open recovery lock=$lock');

      final b2 = FakeVoicePlatformBridge(voices: const [])
        ..musicStartResult = (ok: false, reloading: false, thermalBlocked: true);
      final c2 = MusicRadioController(bridge: b2);
      addTearDown(c2.dispose);
      await c2.activate();
      final d2 = (await c2.saveLyricDraft(title: 'NativeCrit_$lock', rawLyrics: '[verse]\nHot native'))!;
      await c2.singLyricImmediately(d2.id, lock: lock);
      expect(b2.musicStartCalls.length, 1, reason: 'native lock=$lock');
      expect([c2.state, c2.thermalLevel, c2.pendingStartAfterCooldown], [MusicPlaybackState.idle, 'critical', false], reason: 'native lock=$lock');
      expect([c2.playbackMode, c2.pinnedLyricId, c2.tune.activeLyricId, c2.tune.customLyrics, c2.activeTrackLyrics], [MusicPlaybackMode.radio, isNull, isNull, isNull, isNull], reason: 'native lock=$lock');
      expect(c2.takesForLyric(d2.id), isEmpty, reason: 'native lock=$lock');
      expect(c2.studio.lyricById(d2.id)?.inRadioPool, isFalse, reason: 'native lock=$lock');
      b2.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
      b2.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'normal', eventSeq: 1));
      await pumpEventQueue();
      expect(b2.musicStartCalls.length, 1, reason: 'native recovery lock=$lock');
    }
  });

  test('stop and deactivate clear queuedNextLyricId on FreeRadioIntent', () async {
    final bridge = FakeVoicePlatformBridge(voices: const []);
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'Q', rawLyrics: '[verse]\nQueued line'))!;

    ctrl.enqueueLyricNext(draft.id);
    expect(ctrl.queuedNextLyricId, draft.id);
    await ctrl.stop();
    expect(ctrl.queuedNextLyricId, isNull);

    ctrl.enqueueLyricNext(draft.id);
    expect(ctrl.queuedNextLyricId, draft.id);
    await ctrl.deactivate();
    expect(ctrl.queuedNextLyricId, isNull);
  });
}
