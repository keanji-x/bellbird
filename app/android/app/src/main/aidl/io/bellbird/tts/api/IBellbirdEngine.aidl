package io.bellbird.tts.api;

import android.os.ParcelFileDescriptor;
import io.bellbird.tts.api.IBellbirdCallback;
import io.bellbird.tts.api.IBellbirdSession;

/**
 * Bellbird Cross-Process Local Voice Engine Contract (v2).
 *
 * Designed for offline local Binder IPC (zero network I/O) between `io.bellbird.tts`
 * and local audio/accessibility/media clients:
 * - Clients MUST bind with `Context.BIND_AUTO_CREATE | Context.BIND_IMPORTANT` while
 *   holding a foreground media playback service so OEM power managers do not throttle
 *   Bellbird into idle cgroups during screen-off playback.
 * - Single-copy model & NPU HTP graph residency inside `io.bellbird.tts`.
 * - Multi-item batch admission (`1..=256` items, `<= 2000` chars/item, `<= 65536` total chars):
 *   adaptive low-latency B=1 runway (`>= 6s` real buffered audio) followed by Hybrid B=4
 *   burst-and-sleep waves gated by `IBellbirdSession.reportPlaybackProgress(...)` and natural
 *   kernel-pipe backpressure.
 * - Sample-accurate utterance boundaries and optional acoustic pause valleys for hardware
 *   `AudioTrack` PTS synchronization.
 * - Standard v1 error codes (`IBellbirdCallback.ERR_*`):
 *   1001=ERR_INVALID_REQUEST, 1002=ERR_TOO_MANY_ITEMS, 1003=ERR_ENGINE_NOT_READY,
 *   1004=ERR_SYNTHESIS_FAILED, 1005=ERR_STREAM_READ_FAILED, 1006=ERR_UNAUTHORIZED,
 *   1007=ERR_BUSY, 1099=ERR_INTERNAL.
 */
interface IBellbirdEngine {
    /** Returns the native-rate contract API version (2). */
    int getApiVersion();

    /**
     * Non-blocking snapshot of cached engine metadata and runtime capabilities (safe to call
     * on Binder threads). While ok=false, sampleRate is absent. Wait for ok=true
     * before opening a session or allocating the playback track. An early open
     * returns ERR_ENGINE_NOT_READY. Refresh metadata after every reconnect.
     * {
     *   "ok": true,
     *   "apiVersion": 2,
     *   "modelName": "voxcpm2.qtts",
     *   "htpActive": true,
     *   "sampleRate": 48000,
     *   "pcmEncoding": "pcm_s16le",
     *   "channels": 1,
     *   "maxBatchItems": 256,
     *   "maxItemChars": 2000,
     *   "maxTotalChars": 65536,
     *   "supportsBatchSynthesis": true,
     *   "supportsBatch4": true,
     *   "supportsStyleControl": true,
     *   "warmedVoices": ["voxcpm_default"],
     *   "stylePresets": [
     *     { "id": "natural", "displayName": "...", "controlPrompt": "", "description": "", "isCustom": false }
     *   ],
     *   "voices": [
     *     { "id": "...", "displayName": "...", "locale": "zh-CN", "previewText": "..." }
     *   ],
     *   "error": null
     * }
     */
    String getEngineInfoJson();

    /**
     * Asynchronously schedules a one-time silent reference warmup for [voiceId] on the
     * serialized engine executor so zero-shot models stabilize speaker timbre before short
     * utterances. Never blocks the Binder thread; incoming `openBatchStream` sessions cancel
     * any in-flight warmup cleanly.
     *
     * [optionsJson] is optional JSON (reserved for future tuning hints, e.g. `{}`).
     * Returns `true` if already warmed or successfully queued, `false` if rejected (e.g. engine
     * busy with another client UID).
     */
    boolean warmupVoice(String voiceId, String optionsJson);

    /**
     * Opens a continuous native-rate PCM16 mono LE batch audio stream written into [pcmWritePipe].
     * Bellbird takes ownership of closing [pcmWritePipe] on completion, rejection, or cancellation.
     *
     * [requestJson]:
     * {
     *   "expectedSampleRate": 48000, // optional. Must match getEngineInfoJson().sampleRate.
     *   "sessionId": "session_1",
     *   "voiceId": "voxcpm_default",
     *   "speechRate": 1.0,              // finite float, clamped to [0.5, 2.0]
     *   "stylePresetId": "",            // optional known preset ID; unknown IDs fail with ERR_INVALID_REQUEST
     *   "controlPrompt": "",            // optional custom semantic control prompt
     *   "interItemPauseMs": 0,          // optional int ms of silence inserted between items, clamped [0, 2000]
     *   "detectPauses": false,          // optional boolean; opt-in 20ms RMS pause valley reporting
     *   "batchMode": "auto",            // "auto" | "low_latency" | "batch4" (optional "priority" alias)
     *   "warmupVoiceFirst": true,       // optional boolean; warm/stabilize voice before streaming
     *   "items": [
     *     { "id": 1, "token": "item-1", "text": "Hello world.", "style": "" }
     *   ]
     * }
     *
     * Style & pace interaction:
     * - Per-item `style` overrides session `stylePresetId` / `controlPrompt` for that item (it may
     *   reference a known preset ID or supply a custom control prompt). Batch=4 waves only group
     *   consecutive items that share the same effective control prompt.
     * - Across all TTS models, `speechRate` values within `±0.03` of `1.0` snap to exact `1.0f`
     *   for zero-DSP passthrough. On native style-control models (e.g. VoxCPM2), `speechRate` is
     *   applied via 3-zone adaptive TSM capped to `[0.5, 1.5]` while keeping user/role control
     *   prompts untouched; on non-style-control models, `speechRate` is clamped to `[0.5, 2.0]`
     *   before applying the same `±0.03` unity deadband.
     *
     * Preemption & concurrency:
     * - Cross-UID calls while another UID owns an active session are rejected with `ERR_BUSY`.
     * - Same-UID calls cancel the prior session and serialize cleanly on the engine executor.
     */
    IBellbirdSession openBatchStream(
        String requestJson,
        in ParcelFileDescriptor pcmWritePipe,
        IBellbirdCallback callback
    );
}
