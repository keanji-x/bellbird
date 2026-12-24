import 'package:bellbird/features/infinity_fm/player/music_early_skip_tracker.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

typedef _RecordedFeedback = ({String id, String source, String event});

void main() {
  group('MusicEarlySkipTracker', () {
    late List<_RecordedFeedback> recorded;
    late MusicEarlySkipTracker tracker;

    setUp(() {
      recorded = <_RecordedFeedback>[];
      tracker = MusicEarlySkipTracker(
        recordFeedback: ({required id, required source, required event}) async {
          recorded.add((id: id, source: source, event: event));
        },
      );
    });

    test('emits early_skip only after both handoff confirm and target playing on new turn', () {
      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 1,
        id: 'seg_a',
        source: 'fresh',
        listenedMs: 1200,
        opGen: 10,
        isBenchmarkActive: false,
        targetSegmentId: 'seg_b',
      );

      // Target playing before handoff confirmation must not settle early.
      tracker.onTargetEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
        ),
        currentOpGen: 10,
        currentPlayTurnId: 2,
      );
      expect(recorded, isEmpty);

      // Confirming handoff now settles exactly once.
      tracker.confirmPendingEarlySkipHandoff(sourcePlayTurnId: 1, opGen: 10);
      expect(recorded, [(id: 'seg_a', source: 'fresh', event: 'early_skip')]);
      expect(tracker.isTurnFeedbackSettled(1), isTrue);

      // Duplicate confirm/event must not emit again.
      tracker.confirmPendingEarlySkipHandoff(sourcePlayTurnId: 1, opGen: 10);
      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 1,
        id: 'seg_a',
        source: 'fresh',
        listenedMs: 500,
        opGen: 10,
        isBenchmarkActive: false,
        targetSegmentId: 'seg_b',
      );
      tracker.confirmPendingEarlySkipHandoff(sourcePlayTurnId: 1, opGen: 10);
      expect(recorded.length, 1);
    });

    test('skips arming when listened >= 5s, id is empty, or benchmark active', () {
      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 1,
        id: 'seg_a',
        source: 'fresh',
        listenedMs: 5000,
        opGen: 1,
        isBenchmarkActive: false,
        targetSegmentId: 'seg_b',
      );
      tracker.confirmPendingEarlySkipHandoff(opGen: 1);
      tracker.onTargetEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
        ),
        currentOpGen: 1,
        currentPlayTurnId: 2,
      );
      expect(recorded, isEmpty);

      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 2,
        id: '',
        source: 'fresh',
        listenedMs: 100,
        opGen: 2,
        isBenchmarkActive: false,
        targetSegmentId: 'seg_b',
      );
      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 3,
        id: 'probe_1',
        source: 'fresh',
        listenedMs: 100,
        opGen: 3,
        isBenchmarkActive: true,
        targetSegmentId: 'seg_b',
      );
      tracker.confirmPendingEarlySkipHandoff();
      expect(recorded, isEmpty);
    });

    test('retargetPendingEarlySkipOpGen and Target preserve settlement across handoff', () {
      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 4,
        id: 'seg_old',
        source: 'cached',
        listenedMs: 2000,
        opGen: 5,
        isBenchmarkActive: false,
      );
      tracker.retargetPendingEarlySkipOpGen(fromOpGen: 5, toOpGen: 6);
      tracker.retargetPendingEarlySkipTarget(
        opGen: 6,
        targetSegmentId: 'seg_new',
      );

      // Wrong opGen confirmation is ignored.
      tracker.confirmPendingEarlySkipHandoff(opGen: 5);
      tracker.onTargetEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_new',
        ),
        currentOpGen: 6,
        currentPlayTurnId: 5,
      );
      expect(recorded, isEmpty);

      tracker.confirmPendingEarlySkipHandoff(opGen: 6);
      expect(recorded, [(id: 'seg_old', source: 'cached', event: 'early_skip')]);
    });

    test('clears pending early skip on opGen mismatch or unrelated target event', () {
      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 1,
        id: 'seg_a',
        source: 'fresh',
        listenedMs: 1000,
        opGen: 7,
        isBenchmarkActive: false,
        targetSegmentId: 'seg_b',
      );
      tracker.onTargetEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_unrelated',
        ),
        currentOpGen: 7,
        currentPlayTurnId: 2,
      );
      tracker.confirmPendingEarlySkipHandoff(opGen: 7);
      expect(recorded, isEmpty);

      tracker.armPendingEarlySkip(
        sourcePlayTurnId: 2,
        id: 'seg_a',
        source: 'fresh',
        listenedMs: 1000,
        opGen: 8,
        isBenchmarkActive: false,
        targetSegmentId: 'seg_b',
      );
      tracker.onTargetEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
        ),
        currentOpGen: 9,
        currentPlayTurnId: 3,
      );
      tracker.confirmPendingEarlySkipHandoff(opGen: 8);
      expect(recorded, isEmpty);
    });

    test('recordCompleteIfEligible enforces 85% threshold and dedupes turn', () {
      expect(
        tracker.recordCompleteIfEligible(
          turnId: 7,
          trackId: 'seg_x',
          source: 'favorite',
          lastObservedPosMs: 8400,
          durationMs: 10000,
          alreadySent: false,
          isBenchmarkActive: false,
        ),
        isFalse,
      );
      expect(
        tracker.recordCompleteIfEligible(
          turnId: 7,
          trackId: 'seg_x',
          source: 'favorite',
          lastObservedPosMs: 8500,
          durationMs: 10000,
          alreadySent: false,
          isBenchmarkActive: false,
        ),
        isTrue,
      );
      expect(
        tracker.recordCompleteIfEligible(
          turnId: 7,
          trackId: 'seg_x',
          source: 'favorite',
          lastObservedPosMs: 9900,
          durationMs: 10000,
          alreadySent: false,
          isBenchmarkActive: false,
        ),
        isFalse,
      );
      expect(recorded, [(id: 'seg_x', source: 'favorite', event: 'complete')]);
    });

    test('settled turn set evicts oldest entry past 64 turns', () {
      for (var i = 1; i <= 65; i++) {
        tracker.markTurnFeedbackSettled(i);
      }
      expect(tracker.isTurnFeedbackSettled(1), isFalse);
      expect(tracker.isTurnFeedbackSettled(2), isTrue);
      expect(tracker.isTurnFeedbackSettled(65), isTrue);
    });

    test('pendingSkip matches exact opGen and turnId until cleared', () {
      tracker.setPendingSkip(
        opGen: 3,
        turnId: 9,
        trackId: 'seg_p',
        source: 'fresh',
        listenedMs: 900,
      );
      expect(tracker.hasPendingSkipFor(opGen: 3, turnId: 9), isTrue);
      expect(tracker.hasPendingSkipFor(opGen: 4, turnId: 9), isFalse);
      expect(tracker.hasPendingSkipFor(opGen: 3, turnId: 10), isFalse);
      tracker.clearPendingSkip();
      expect(tracker.hasPendingSkipFor(opGen: 3, turnId: 9), isFalse);
      expect(tracker.pendingSkip, isNull);
    });
  });
}
