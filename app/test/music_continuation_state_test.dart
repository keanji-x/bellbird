import 'package:bellbird/features/infinity_fm/player/music_continuation_state.dart';
import 'package:bellbird/features/infinity_fm/player/music_playback_state.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('MusicContinuationState', () {
    test('deduplicates segment play counting across start and playing events', () {
      final state = MusicContinuationState()..onBeginContinuousPlay();

      expect(state.recordSegmentPlayed(''), isFalse);
      expect(state.segmentsPlayed, 0);

      expect(state.recordSegmentPlayed('seg_1'), isTrue);
      expect(state.segmentsPlayed, 1);
      expect(state.lastCountedSegmentId, 'seg_1');

      // Repeated playing events for the same segment never double-count.
      state.reconcileEvent(
        state: MusicPlaybackState.playing,
        incomingSegmentId: 'seg_1',
        segmentChanged: false,
        eventBufferingPaused: false,
        eventNpuReleased: false,
        isPlayingFavorite: false,
      );
      expect(state.segmentsPlayed, 1);

      // Favorites do not increment radio segment counter.
      state.reconcileEvent(
        state: MusicPlaybackState.playing,
        incomingSegmentId: 'fav_1',
        segmentChanged: true,
        eventBufferingPaused: false,
        eventNpuReleased: false,
        isPlayingFavorite: true,
      );
      expect(state.segmentsPlayed, 1);

      // Transition to a new radio segment increments once.
      state.reconcileEvent(
        state: MusicPlaybackState.playing,
        incomingSegmentId: 'seg_2',
        segmentChanged: true,
        eventBufferingPaused: false,
        eventNpuReleased: true,
        isPlayingFavorite: false,
      );
      expect(state.segmentsPlayed, 2);
      expect(state.lastCountedSegmentId, 'seg_2');
      expect(state.npuReleased, isTrue);
    });

    test('preserves isPromotedBuffering across bufferingPaused wait and clears on exit/error', () {
      final state = MusicContinuationState()..onBeginContinuousPlay();

      // Seamless continuation entering generating sets isPromotedBuffering.
      state.reconcileEvent(
        state: MusicPlaybackState.generating,
        incomingSegmentId: 'seg_2',
        segmentChanged: true,
        eventBufferingPaused: false,
        eventNpuReleased: true,
        isPlayingFavorite: false,
      );
      expect(state.isPromotedBuffering, isTrue);
      expect(state.npuReleased, isTrue);

      // Pause during StartGate wait keeps isPromotedBuffering true.
      state.reconcileEvent(
        state: MusicPlaybackState.paused,
        incomingSegmentId: 'seg_2',
        segmentChanged: false,
        eventBufferingPaused: true,
        eventNpuReleased: true,
        isPlayingFavorite: false,
      );
      expect(state.isPromotedBuffering, isTrue);
      expect(state.bufferingPaused, isTrue);

      // Ordinary pause (bufferingPaused=false) clears isPromotedBuffering.
      state.reconcileEvent(
        state: MusicPlaybackState.paused,
        incomingSegmentId: 'seg_2',
        segmentChanged: false,
        eventBufferingPaused: false,
        eventNpuReleased: true,
        isPlayingFavorite: false,
      );
      expect(state.isPromotedBuffering, isFalse);
      expect(state.bufferingPaused, isFalse);

      // Re-enter promoted buffering then verify error clears everything.
      state.reconcileEvent(
        state: MusicPlaybackState.generating,
        incomingSegmentId: 'seg_3',
        segmentChanged: true,
        eventBufferingPaused: false,
        eventNpuReleased: true,
        isPlayingFavorite: false,
      );
      expect(state.isPromotedBuffering, isTrue);

      state.reconcileEvent(
        state: MusicPlaybackState.error,
        incomingSegmentId: 'seg_3',
        segmentChanged: false,
        eventBufferingPaused: true,
        eventNpuReleased: true,
        isPlayingFavorite: false,
      );
      expect(state.isPromotedBuffering, isFalse);
      expect(state.bufferingPaused, isFalse);
      expect(state.npuReleased, isFalse);
      expect(state.continuousRadioActive, isFalse);
    });

    test('clears bufferingPaused on idle and absorbs expected critical thermal idle', () {
      final state = MusicContinuationState()..onPauseBufferingWait();
      expect(state.bufferingPaused, isTrue);

      // Expected critical thermal recovery idle keeps bufferingPaused.
      final absorbed = state.reconcileBufferingPausedEvent(
        state: MusicPlaybackState.idle,
        error: null,
        incomingSegmentId: 'seg_1',
        currentSegmentId: 'seg_1',
        eventNpuReleased: false,
        waitingThermalRecovery: true,
        prebuffering: false,
        bufferedNext: false,
      );
      expect(absorbed, isTrue);
      expect(state.bufferingPaused, isTrue);

      // Non-thermal idle clears bufferingPaused and exits wait.
      final absorbedUnexpected = state.reconcileBufferingPausedEvent(
        state: MusicPlaybackState.idle,
        error: null,
        incomingSegmentId: 'seg_1',
        currentSegmentId: 'seg_1',
        eventNpuReleased: false,
        waitingThermalRecovery: false,
        prebuffering: false,
        bufferedNext: false,
      );
      expect(absorbedUnexpected, isFalse);
      expect(state.bufferingPaused, isFalse);

      // reconcileEvent also never leaves bufferingPaused true on idle.
      state.reconcileEvent(
        state: MusicPlaybackState.idle,
        incomingSegmentId: 'seg_1',
        segmentChanged: false,
        eventBufferingPaused: true,
        eventNpuReleased: false,
        isPlayingFavorite: false,
      );
      expect(state.bufferingPaused, isFalse);
    });

    test('shouldStartFreshOnBufferingResume matches idle thermal recovery rule', () {
      final state = MusicContinuationState();

      expect(
        state.shouldStartFreshOnBufferingResume(
          waitingThermalRecovery: true,
          bufferedNext: false,
          prebuffering: false,
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
        ),
        isTrue,
      );
      expect(
        state.shouldStartFreshOnBufferingResume(
          waitingThermalRecovery: true,
          bufferedNext: true,
          prebuffering: false,
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
        ),
        isFalse,
      );
      expect(
        state.shouldStartFreshOnBufferingResume(
          waitingThermalRecovery: true,
          bufferedNext: false,
          prebuffering: true,
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
        ),
        isFalse,
      );
      expect(
        state.shouldStartFreshOnBufferingResume(
          waitingThermalRecovery: true,
          bufferedNext: false,
          prebuffering: false,
          allowAutoPrebuffer: false,
          isPlayingFavorite: false,
        ),
        isFalse,
      );
      expect(
        state.shouldStartFreshOnBufferingResume(
          waitingThermalRecovery: true,
          bufferedNext: false,
          prebuffering: false,
          allowAutoPrebuffer: true,
          isPlayingFavorite: true,
        ),
        isFalse,
      );
    });

    test('canTriggerEarlyPrebuffer enforces thermal, flag, and dedupe guards', () {
      final state = MusicContinuationState()..onBeginContinuousPlay();

      expect(
        state.canTriggerEarlyPrebuffer(
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
          segmentId: 'seg_1',
          currentSegmentId: 'seg_1',
          npuReleased: true,
          thermalLevel: 'normal',
          state: MusicPlaybackState.playing,
          bufferedNext: false,
          prebuffering: false,
          hasPrebufferedForSegment: false,
        ),
        isTrue,
      );

      // Allowed under moderate thermal (soft-landing keeps overlap active).
      expect(
        state.canTriggerEarlyPrebuffer(
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
          segmentId: 'seg_1',
          currentSegmentId: 'seg_1',
          npuReleased: true,
          thermalLevel: 'moderate',
          state: MusicPlaybackState.playing,
          bufferedNext: false,
          prebuffering: false,
          hasPrebufferedForSegment: false,
        ),
        isTrue,
      );

      // Blocked under severe thermal.
      expect(
        state.canTriggerEarlyPrebuffer(
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
          segmentId: 'seg_1',
          currentSegmentId: 'seg_1',
          npuReleased: true,
          thermalLevel: 'severe',
          state: MusicPlaybackState.playing,
          bufferedNext: false,
          prebuffering: false,
          hasPrebufferedForSegment: false,
        ),
        isFalse,
      );

      // Blocked when already prebuffered for this segment.
      expect(
        state.canTriggerEarlyPrebuffer(
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
          segmentId: 'seg_1',
          currentSegmentId: 'seg_1',
          npuReleased: true,
          thermalLevel: 'normal',
          state: MusicPlaybackState.playing,
          bufferedNext: false,
          prebuffering: false,
          hasPrebufferedForSegment: true,
        ),
        isFalse,
      );

      // Blocked when paused for buffering.
      state.onPauseBufferingWait();
      expect(
        state.canTriggerEarlyPrebuffer(
          allowAutoPrebuffer: true,
          isPlayingFavorite: false,
          segmentId: 'seg_1',
          currentSegmentId: 'seg_1',
          npuReleased: true,
          thermalLevel: 'normal',
          state: MusicPlaybackState.generating,
          bufferedNext: false,
          prebuffering: false,
          hasPrebufferedForSegment: false,
        ),
        isFalse,
      );
    });

    test('lifecycle transitions reset flags consistently', () {
      final state = MusicContinuationState()
        ..onBeginContinuousPlay()
        ..reconcileEvent(
          state: MusicPlaybackState.generating,
          incomingSegmentId: 'seg_2',
          segmentChanged: true,
          eventBufferingPaused: true,
          eventNpuReleased: true,
          isPlayingFavorite: false,
        );
      expect(state.isPromotedBuffering, isTrue);
      expect(state.bufferingPaused, isTrue);
      expect(state.npuReleased, isTrue);

      state.onStartNewSegment();
      expect(state.bufferingPaused, isFalse);
      expect(state.explicitlyStopped, isFalse);
      expect(state.isPromotedBuffering, isFalse);
      expect(state.npuReleased, isFalse);

      state.onStop();
      expect(state.explicitlyStopped, isTrue);
      expect(state.continuousRadioActive, isFalse);

      state.onFavoriteStart();
      expect(state.explicitlyStopped, isFalse);
      expect(state.continuousRadioActive, isFalse);
      expect(state.isPromotedBuffering, isFalse);
      expect(state.bufferingPaused, isFalse);
      expect(state.npuReleased, isFalse);
    });
  });
}
