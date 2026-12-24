import 'package:bellbird/features/infinity_fm/player/music_prebuffer_state.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_policy.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('isMusicEventForCurrentSession', () {
    test('accepts matching prebuffer cancellation even with empty incoming ID', () {
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: '',
          isIdleState: false,
          prebufferCancelled: true,
          prebufferSegmentId: 'seg_2',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: 'seg_2',
          playingFavoriteId: null,
        ),
        isTrue,
      );
    });

    test('drops empty-ID idle snapshot when a segment or favorite is bound', () {
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: '',
          isIdleState: true,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: null,
          playingFavoriteId: null,
        ),
        isFalse,
      );
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: '',
          isIdleState: true,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: '',
          prebufferedSegmentId: null,
          playingFavoriteId: 'fav_1',
        ),
        isFalse,
      );
    });

    test('always accepts empty-ID remote actions and prebuffer cancellations', () {
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: '',
          isIdleState: true,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: 'pause',
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: null,
          playingFavoriteId: null,
        ),
        isTrue,
      );
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: '',
          isIdleState: true,
          prebufferCancelled: true,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: null,
          playingFavoriteId: null,
        ),
        isTrue,
      );
    });

    test('filters strictly to active favorite when playingFavoriteId is set', () {
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: 'fav_1',
          isIdleState: false,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: 'seg_2',
          playingFavoriteId: 'fav_1',
        ),
        isTrue,
      );
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: 'seg_1',
          isIdleState: false,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: 'seg_2',
          playingFavoriteId: 'fav_1',
        ),
        isFalse,
      );
    });

    test('accepts current or prebuffered segment and rejects stale segments', () {
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: 'seg_1',
          isIdleState: false,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: 'seg_2',
          playingFavoriteId: null,
        ),
        isTrue,
      );
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: 'seg_2',
          isIdleState: false,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: 'seg_2',
          playingFavoriteId: null,
        ),
        isTrue,
      );
      expect(
        isMusicEventForCurrentSession(
          incomingSegmentId: 'seg_old',
          isIdleState: false,
          prebufferCancelled: false,
          prebufferSegmentId: '',
          remoteAction: null,
          currentSegmentId: 'seg_1',
          prebufferedSegmentId: 'seg_2',
          playingFavoriteId: null,
        ),
        isFalse,
      );
    });
  });

  group('MusicRemoteActionGate', () {
    test('deduplicates strictly by monotonic remoteActionSeq when > 0', () {
      final gate = MusicRemoteActionGate(nowMs: () => 0);

      expect(gate.accept(remoteAction: 'skip_next', remoteActionSeq: 1), isTrue);
      expect(gate.accept(remoteAction: 'skip_next', remoteActionSeq: 1), isFalse);
      expect(gate.accept(remoteAction: 'pause', remoteActionSeq: 0), isTrue);
      expect(gate.accept(remoteAction: 'play', remoteActionSeq: 2), isTrue);
      expect(gate.accept(remoteAction: 'stop', remoteActionSeq: 1), isFalse);
      expect(gate.lastRemoteActionSeq, 2);
    });

    test('debounces unsequenced skip_next within 400 ms using injected clock', () {
      var clock = 1000;
      final gate = MusicRemoteActionGate(nowMs: () => clock);

      expect(gate.accept(remoteAction: 'skip_next', remoteActionSeq: 0), isTrue);
      clock = 1399;
      expect(gate.accept(remoteAction: 'skip_next', remoteActionSeq: 0), isFalse);
      clock = 1400;
      expect(gate.accept(remoteAction: 'skip_next', remoteActionSeq: 0), isTrue);
      expect(gate.lastRemoteSkipMs, 1400);
    });
  });

  group('Thermal prebuffer policies', () {
    test('returns expected trigger ratios and auto-prebuffer gates', () {
      expect(prebufferTriggerRatioForThermal('normal'), 0.30);
      expect(prebufferTriggerRatioForThermal('moderate'), 0.30);
      expect(prebufferTriggerRatioForThermal('severe'), 0.70);
      expect(prebufferTriggerRatioForThermal('critical'), 1.0);
      expect(prebufferTriggerRatioForThermal('unknown'), 0.30);

      expect(allowsAutoPrebufferForThermal('normal'), isTrue);
      expect(allowsAutoPrebufferForThermal('moderate'), isTrue);
      expect(allowsAutoPrebufferForThermal('severe'), isTrue);
      expect(allowsAutoPrebufferForThermal('critical'), isFalse);
    });

    test('shouldTriggerEarlyPrebuffer permits normal and moderate thermal in generating or playing', () {
      for (final state in MusicPlaybackState.values) {
        final expectedActive =
            state == MusicPlaybackState.generating ||
            state == MusicPlaybackState.playing;
        for (final level in ['normal', 'moderate']) {
          expect(
            shouldTriggerEarlyPrebuffer(
              npuReleased: true,
              thermalLevel: level,
              state: state,
            ),
            expectedActive,
            reason: 'npuReleased=true level=$level state=$state',
          );
          expect(
            shouldTriggerEarlyPrebuffer(
              npuReleased: false,
              thermalLevel: level,
              state: state,
            ),
            isFalse,
            reason: 'npuReleased=false level=$level state=$state',
          );
        }
        for (final level in ['severe', 'critical', 'unknown']) {
          expect(
            shouldTriggerEarlyPrebuffer(
              npuReleased: true,
              thermalLevel: level,
              state: state,
            ),
            isFalse,
            reason: 'npuReleased=true level=$level state=$state',
          );
        }
      }
    });
  });

  group('MusicPrebufferState', () {
    test('enforces maxPrebufferErrorRetries and clears prebuffered marker only within budget', () {
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(seconds: 45),
      );
      addTearDown(state.dispose);

      state.beginPrebuffer(forSegmentId: 'seg_1', nextSegmentId: 'seg_2');
      expect(state.prebuffering, isTrue);
      expect(state.hasPrebufferedFor('seg_1'), isTrue);

      final first = state.handlePrebufferCancelled(
        cancelledSegmentId: 'seg_2',
        currentSegmentId: 'seg_1',
        reason: 'error',
      );
      expect(first.matchesPending, isTrue);
      expect(first.retryCount, 1);
      expect(state.prebuffering, isFalse);
      expect(state.prebufferedSegmentId, isNull);
      expect(state.hasPrebufferedFor('seg_1'), isFalse);

      state.beginPrebuffer(forSegmentId: 'seg_1', nextSegmentId: 'seg_3');
      final second = state.handlePrebufferCancelled(
        cancelledSegmentId: 'seg_3',
        currentSegmentId: 'seg_1',
        reason: 'error',
      );
      expect(second.matchesPending, isTrue);
      expect(second.retryCount, 2);
      expect(state.hasPrebufferedFor('seg_1'), isTrue);
    });

    test('non-error cancellation ignores retry counter and allows future prebuffer', () {
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(seconds: 45),
      );
      addTearDown(state.dispose);

      state.beginPrebuffer(forSegmentId: 'seg_1', nextSegmentId: 'seg_2');
      final outcome = state.handlePrebufferCancelled(
        cancelledSegmentId: 'seg_2',
        currentSegmentId: 'seg_1',
        reason: 'thermal_critical',
      );
      expect(outcome.matchesPending, isTrue);
      expect(outcome.retryCount, 0);
      expect(state.errorRetryCountFor('seg_1'), 0);
      expect(state.hasPrebufferedFor('seg_1'), isFalse);
    });

    test('clearAll cancels timer, resets flags, and bumps prebufferGen', () async {
      var fired = false;
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(milliseconds: 20),
      );
      addTearDown(state.dispose);

      final genBefore = state.beginPrebuffer(
        forSegmentId: 'seg_1',
        nextSegmentId: 'seg_2',
      );
      state.absorbBufferedNext(15000);
      state.setAwaitingStartSegmentId('seg_2');
      state.setContinuingForSegmentId('seg_1');
      state.enterLateWait(
        allowAutoPrebuffer: true,
        onTimeout: () => fired = true,
      );
      expect(state.waitingForLatePrebuffer, isTrue);
      expect(state.hasLatePrebufferTimer, isTrue);

      state.clearAll();
      await Future<void>.delayed(const Duration(milliseconds: 40));

      expect(fired, isFalse);
      expect(state.prebufferGen, greaterThan(genBefore));
      expect(state.prebuffering, isFalse);
      expect(state.bufferedNext, isFalse);
      expect(state.bufferedMs, 0);
      expect(state.prebufferedSegmentId, isNull);
      expect(state.awaitingStartSegmentId, isNull);
      expect(state.continuingForSegmentId, isNull);
      expect(state.waitingForLatePrebuffer, isFalse);
      expect(state.waitingThermalRecovery, isFalse);
      expect(state.hasLatePrebufferTimer, isFalse);
      expect(state.hasPrebufferedFor('seg_1'), isFalse);
    });

    test('critical thermal wait suppresses timer and clears awaitingStartSegmentId', () async {
      var fired = false;
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(milliseconds: 20),
      );
      addTearDown(state.dispose);

      state.setAwaitingStartSegmentId('seg_2');
      state.enterLateWait(
        allowAutoPrebuffer: false,
        onTimeout: () => fired = true,
      );
      await Future<void>.delayed(const Duration(milliseconds: 40));

      expect(fired, isFalse);
      expect(state.waitingForLatePrebuffer, isTrue);
      expect(state.waitingThermalRecovery, isTrue);
      expect(state.awaitingStartSegmentId, isNull);
      expect(state.hasLatePrebufferTimer, isFalse);
    });

    test('shouldAutoPrebuffer and onSegmentChanged respect threshold and transitions', () {
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(seconds: 45),
      );
      addTearDown(state.dispose);

      expect(
        state.shouldAutoPrebuffer(
          segmentId: 'seg_1',
          positionMs: 8999,
          durationMs: 30000,
          triggerRatio: 0.30,
        ),
        isFalse,
      );
      expect(
        state.shouldAutoPrebuffer(
          segmentId: 'seg_1',
          positionMs: 9000,
          durationMs: 30000,
          triggerRatio: 0.30,
        ),
        isTrue,
      );

      state.beginPrebuffer(forSegmentId: 'seg_1', nextSegmentId: 'seg_2');
      expect(
        state.shouldAutoPrebuffer(
          segmentId: 'seg_1',
          positionMs: 20000,
          durationMs: 30000,
          triggerRatio: 0.30,
        ),
        isFalse,
      );

      state.onSegmentChanged('seg_2');
      expect(state.prebufferedSegmentId, isNull);
      expect(state.prebuffering, isFalse);
      expect(state.errorRetryCountFor('seg_1'), 0);
    });

    test('recordPrebufferProgress advances monotonically and ignores duplicates/regressions', () {
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(seconds: 60),
      );
      addTearDown(state.dispose);

      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.none,
          current: 5,
          total: 10,
        ),
        isFalse,
      );
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.encodingText,
          current: 0,
          total: 1,
        ),
        isTrue,
      );
      // Duplicate heartbeat must NOT count as advancement.
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.encodingText,
          current: 0,
          total: 1,
        ),
        isFalse,
      );
      // Moving to composingLm advances.
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.composingLm,
          current: 10,
          total: 750,
        ),
        isTrue,
      );
      // Regression inside same stage must NOT count as advancement.
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.composingLm,
          current: 9,
          total: 750,
        ),
        isFalse,
      );
      // Independent per-stage high-water: encodingText 1 > 0 advances, repeat 0 or 1 rejected.
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.encodingText,
          current: 1,
          total: 1,
        ),
        isTrue,
      );
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.encodingText,
          current: 0,
          total: 1,
        ),
        isFalse,
      );
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.encodingText,
          current: 1,
          total: 1,
        ),
        isFalse,
      );
      // Forward progress inside composingLm advances.
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.composingLm,
          current: 100,
          total: 750,
        ),
        isTrue,
      );
      // P2-3: Regressed current with higher total (100/750 -> 90/751 -> 100/750)
      // and total-only jitter (100/751) MUST NOT reset the watchdog.
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.composingLm,
          current: 90,
          total: 751,
        ),
        isFalse,
      );
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.composingLm,
          current: 100,
          total: 750,
        ),
        isFalse,
      );
      expect(
        state.recordPrebufferProgress(
          stage: MusicGenStage.composingLm,
          current: 100,
          total: 751,
        ),
        isFalse,
      );
      expect(state.prebufferStage, MusicGenStage.composingLm);
      expect(state.prebufferStageCurrent, 100);
      expect(state.prebufferStageTotal, 750);

      // Completed prebuffer snapshot resets tracked signature.
      state.syncBufferedSnapshot(bufferedNext: true, bufferedMs: 30000);
      expect(state.prebufferStage, MusicGenStage.none);
      expect(state.prebufferStageCurrent, 0);
      expect(state.prebufferStageTotal, 0);
    });

    test('independent stage high-water allows interleaved multi-window flow and decode progress', () {
      final state = MusicPrebufferState(
        latePrebufferTimeout: const Duration(seconds: 60),
      );
      addTearDown(state.dispose);

      // Window 1 DiT steps 1..16
      expect(state.recordPrebufferProgress(stage: MusicGenStage.renderingFlow, current: 1, total: 32), isTrue);
      expect(state.recordPrebufferProgress(stage: MusicGenStage.renderingFlow, current: 16, total: 32), isTrue);
      // Concurrent GPU decode reports chunk #1
      expect(state.recordPrebufferProgress(stage: MusicGenStage.decodingAudio, current: 192000, total: 1920000), isTrue);
      // Window 2 DiT steps 17..32 MUST still advance despite earlier decodingAudio report
      expect(state.recordPrebufferProgress(stage: MusicGenStage.renderingFlow, current: 17, total: 32), isTrue);
      expect(state.recordPrebufferProgress(stage: MusicGenStage.renderingFlow, current: 32, total: 32), isTrue);
      // Stale/regressed values on either stage must NOT advance
      expect(state.recordPrebufferProgress(stage: MusicGenStage.renderingFlow, current: 16, total: 32), isFalse);
      expect(state.recordPrebufferProgress(stage: MusicGenStage.decodingAudio, current: 192000, total: 1920000), isFalse);
      // Clearing wait resets stage high-water map
      state.cancelWait();
      expect(state.recordPrebufferProgress(stage: MusicGenStage.renderingFlow, current: 1, total: 16), isTrue);
    });
  });

  group('MusicPlaybackEvent prebuffer progress compatibility', () {
    test('defaults missing prebufferStage/eventSeq fields cleanly and parses new ones', () {
      final legacy = MusicPlaybackEvent.fromMap({
        'state': 'idle',
        'segmentId': 'seg_1',
      });
      expect(legacy.prebufferStage, MusicGenStage.none);
      expect(legacy.prebufferStageCurrent, 0);
      expect(legacy.prebufferStageTotal, 0);
      expect(legacy.eventSeq, 0);
      expect(legacy.npuReleased, isFalse);

      final withHeartbeat = MusicPlaybackEvent.fromMap({
        'state': 'idle',
        'segmentId': 'seg_1',
        'prebufferStage': 'composing_lm',
        'prebufferStageCurrent': 360,
        'prebufferStageTotal': 750,
        'eventSeq': 42,
        'npuReleased': true,
      });
      expect(withHeartbeat.prebufferStage, MusicGenStage.composingLm);
      expect(withHeartbeat.prebufferStageCurrent, 360);
      expect(withHeartbeat.prebufferStageTotal, 750);
      expect(withHeartbeat.eventSeq, 42);
      expect(withHeartbeat.npuReleased, isTrue);
    });
  });
}
