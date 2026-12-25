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
