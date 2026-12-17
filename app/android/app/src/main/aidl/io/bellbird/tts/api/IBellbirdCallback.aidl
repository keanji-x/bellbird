package io.bellbird.tts.api;

/**
 * Non-blocking oneway callback from Bellbird's batch synthesis worker back to the client.
 *
 * All sample indices (`startSample`, `sampleCount`, `totalSamples`) are 0-based native-rate mono
 * PCM16 frame offsets within the continuous stream written to `pcmWritePipe`, including any
 * client-requested `interItemPauseMs` silence inserted between items.
 */
oneway interface IBellbirdCallback {
    /** Frozen v1 error codes delivered via `onSessionError`. */
    const int ERR_INVALID_REQUEST = 1001;
    const int ERR_TOO_MANY_ITEMS = 1002;
    const int ERR_ENGINE_NOT_READY = 1003;
    const int ERR_SYNTHESIS_FAILED = 1004;
    const int ERR_STREAM_READ_FAILED = 1005;
    const int ERR_UNAUTHORIZED = 1006;
    const int ERR_BUSY = 1007;
    const int ERR_INTERNAL = 1099;

    /** Configure playback at exactly this rate. The rate is fixed for the entire session. */
    void onSessionStarted(String sessionId, int sampleRate, int channels);

    /** Emitted right before the first PCM sample of [utteranceId] is written to the pipe. */
    void onUtteranceStarted(
        String sessionId,
        int utteranceId,
        String utteranceToken,
        long startSample
    );

    /**
     * Emitted as soon as [utteranceId] finishes writing all PCM samples to the pipe.
     *
     * [startSample] tracks the actual continuous PCM stream cursor (including any preceding
     * `interItemPauseMs` pauses). [pauseOffsetsMs] reports detected acoustic silence valleys
     * (ms relative to utterance start) when `detectPauses` is enabled, or an empty array otherwise.
     */
    void onUtteranceMapped(
        String sessionId,
        int utteranceId,
        String utteranceToken,
        long startSample,
        long sampleCount,
        in int[] pauseOffsetsMs
    );

    /** Emitted when all requested items in the session finished cleanly. */
    void onSessionCompleted(String sessionId, long totalSamples);

    /** Emitted on non-cancellation validation, policy, synthesis, or pipe errors. */
    void onSessionError(String sessionId, int errorCode, String message);
}
