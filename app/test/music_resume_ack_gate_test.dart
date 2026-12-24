import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_resume_ack_gate.dart';
import 'package:flutter_test/flutter_test.dart';

MusicPlaybackEvent _event({
  MusicPlaybackState state = MusicPlaybackState.paused,
  bool bufferingPaused = false,
  int eventSeq = 0,
  String? remoteAction,
  bool prebufferCancelled = false,
}) => MusicPlaybackEvent(
  state: state,
  bufferingPaused: bufferingPaused,
  eventSeq: eventSeq,
  remoteAction: remoteAction,
  prebufferCancelled: prebufferCancelled,
);

void main() {
  group('MusicResumeAckGate', () {
    test('queues ordinary events while in flight and caps at 64 dropping oldest', () {
      final gate = MusicResumeAckGate()..begin();

      for (var i = 1; i <= 70; i++) {
        expect(
          gate.bufferIfInFlight(_event(eventSeq: i), fromReplay: false),
          isTrue,
        );
      }
      expect(gate.pendingCount, MusicResumeAckGate.maxPendingEvents);

      final replayed = gate.settle(floor: 75, lastStateEventSeq: 0);
      expect(replayed.length, MusicResumeAckGate.maxPendingEvents);
      expect(replayed.first.eventSeq, 7);
      expect(replayed.last.eventSeq, 70);
      expect(gate.awaitingFuture, isFalse);
      expect(gate.seqFloor, 75);
      expect(gate.pendingCount, 0);
    });

    test('bypasses remoteAction, prebufferCancelled, error, and replay events', () {
      final gate = MusicResumeAckGate()..begin();

      expect(
        gate.bufferIfInFlight(_event(remoteAction: 'pause'), fromReplay: false),
        isFalse,
      );
      expect(
        gate.bufferIfInFlight(_event(prebufferCancelled: true), fromReplay: false),
        isFalse,
      );
      expect(
        gate.bufferIfInFlight(_event(state: MusicPlaybackState.error), fromReplay: false),
        isFalse,
      );
      expect(
        gate.bufferIfInFlight(_event(eventSeq: 10), fromReplay: true),
        isFalse,
      );
      expect(gate.pendingCount, 0);
    });

    test('drops events strictly below seq floor and clears on event >= floor', () {
      final gate = MusicResumeAckGate()..begin();
      gate.settle(floor: 12, lastStateEventSeq: 10);

      expect(gate.shouldDropEvent(_event(eventSeq: 0)), isTrue);
      expect(gate.shouldDropEvent(_event(eventSeq: 11)), isTrue);
      expect(gate.awaitingAck, isTrue);

      expect(
        gate.shouldDropEvent(_event(state: MusicPlaybackState.playing, eventSeq: 12)),
        isFalse,
      );
      expect(gate.awaitingAck, isFalse);
      expect(gate.seqFloor, isNull);
    });

    test('settle clears immediately when lastStateEventSeq already reached floor', () {
      final gate = MusicResumeAckGate()..begin();
      gate.bufferIfInFlight(_event(eventSeq: 9), fromReplay: false);

      final replayed = gate.settle(floor: 12, lastStateEventSeq: 12);
      expect(replayed.single.eventSeq, 9);
      expect(gate.awaitingAck, isFalse);
      expect(gate.seqFloor, isNull);
    });

    test('when resolved without floor drops stale bufferingPaused=true and clears on false', () {
      final gate = MusicResumeAckGate()..begin();
      gate.settle(floor: null, lastStateEventSeq: 0);

      expect(gate.resolvedWithoutFloor, isTrue);
      expect(gate.shouldDropEvent(_event(bufferingPaused: true)), isTrue);
      expect(gate.awaitingAck, isTrue);

      expect(
        gate.shouldDropEvent(_event(state: MusicPlaybackState.playing, bufferingPaused: false)),
        isFalse,
      );
      expect(gate.awaitingAck, isFalse);
    });

    test('while awaiting floor drops bufferingPaused=true without clearing on heartbeat', () {
      final gate = MusicResumeAckGate()..begin();

      expect(
        gate.shouldDropEvent(_event(state: MusicPlaybackState.playing, bufferingPaused: false)),
        isFalse,
      );
      expect(gate.awaitingAck, isTrue);
      expect(gate.shouldDropEvent(_event(bufferingPaused: true)), isTrue);
      expect(gate.awaitingAck, isTrue);
    });

    test('clear and settle after clear discard queued events cleanly', () {
      final gate = MusicResumeAckGate()..begin();
      gate.bufferIfInFlight(_event(eventSeq: 5), fromReplay: false);
      gate.clear();

      expect(gate.awaitingAck, isFalse);
      expect(gate.pendingCount, 0);
      expect(gate.settle(floor: 10, lastStateEventSeq: 0), isEmpty);
    });

    test('clearPending empties buffer without clearing awaitingAck flag', () {
      final gate = MusicResumeAckGate()..begin();
      gate.bufferIfInFlight(_event(eventSeq: 5), fromReplay: false);
      gate.clearPending();

      expect(gate.awaitingAck, isTrue);
      expect(gate.pendingCount, 0);
    });
  });
}
