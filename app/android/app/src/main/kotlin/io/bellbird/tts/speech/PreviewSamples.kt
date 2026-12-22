package io.bellbird.tts.speech


/** Write only [first, end), tolerating partial writes and a full output queue. */
internal fun streamPreviewSamples(
    first: Int,
    end: Int,
    cancelled: () -> Boolean,
    write: (offset: Int, length: Int) -> Int,
): Boolean {
    var cursor = first
    var stalls = 0
    while (cursor < end && !cancelled()) {
        val length = minOf(4096, end - cursor)
        val written = write(cursor, length)
        check(written in 0..length) { "AudioTrack write failed: $written" }
        if (written == 0) {
            check(++stalls <= 500) { "AudioTrack stalled" }
            Thread.sleep(8)
        } else {
            stalls = 0
            cursor += written
        }
    }
    return cursor == end && !cancelled()
}

/**
 * Compute how many PCM16 silence bytes to append after the final speech chunk so AudioFlinger
 * releases `FS_FILLING` on short clips (`totalWrittenBytes < bufferSizeInBytes`) and flushes the
 * last partial mixer/resampler block without underrunning while `playbackHeadPosition` drains.
 */
internal fun previewDrainSilencePadBytes(
    totalWrittenBytes: Long,
    bufferSizeInBytes: Int,
    minBufSize: Int,
): Long {
    if (totalWrittenBytes <= 0L) return 0L
    val minPad = minBufSize.coerceAtLeast(0).toLong()
    val fillShortClip = (bufferSizeInBytes.coerceAtLeast(0).toLong() - totalWrittenBytes).coerceAtLeast(0L)
    val raw = maxOf(minPad, fillShortClip)
    return raw and 1L.inv() // Preserve 2-byte PCM16 mono frame alignment.
}

private fun framesToMillisSafe(frames: Long, sampleRate: Int): Long {
    if (frames <= 0L || sampleRate <= 0) return 0L
    val sr = sampleRate.toLong()
    val wholeSec = frames / sr
    val remFrames = frames % sr
    val secMs = if (wholeSec > Long.MAX_VALUE / 1_000L) Long.MAX_VALUE else wholeSec * 1_000L
    val remMs = (remFrames * 1_000L) / sr
    return if (secMs > Long.MAX_VALUE - remMs) Long.MAX_VALUE else secMs + remMs
}

/**
 * Wait for a playing streaming `AudioTrack` to advance its `playbackHeadPosition` through
 * [totalFrames] before `pause()/flush()/release()`, remaining cancellable within ~[pollIntervalMs]
 * and bounded against stalled HAL playback heads.
 *
 * Callers MUST keep `AudioTrack` in `PLAYSTATE_PLAYING` (do NOT call `track.stop()` beforehand,
 * because AOSP resets `playbackHeadPosition` to 0 immediately on `stop()` for PCM `MODE_STREAM`).
 *
 * Returns `true` when playback drained naturally without cancellation, or `false` if cancelled.
 */
internal fun drainAudioTrackPlayback(
    totalFrames: Long,
    sampleRate: Int,
    bufferFrames: Int,
    cancelled: () -> Boolean,
    headPosition: () -> Long,
    onProgress: (headFrames: Long) -> Unit = {},
    nowMs: () -> Long = { System.nanoTime() / 1_000_000L },
    sleepMs: (Long) -> Unit = { Thread.sleep(it) },
    pollIntervalMs: Long = 10L,
    initialStallTimeoutMs: Long = 1_000L,
    stallTimeoutMs: Long = 350L,
    tailGraceMs: Long = 80L,
): Boolean {
    if (totalFrames <= 0L || sampleRate <= 0) return !cancelled()
    if (cancelled()) return false

    val pollMs = pollIntervalMs.coerceAtLeast(1L)
    val startMs = nowMs()
    var lastHead = headPosition().coerceAtLeast(0L)
    val initialHead = lastHead
    var lastAdvanceMs = startMs
    var lastProgressMs = startMs
    val remainingFrames = (totalFrames - lastHead).coerceAtLeast(0L)
    val remainingAudioMs = framesToMillisSafe(remainingFrames, sampleRate)
    val bufferMs = framesToMillisSafe(bufferFrames.coerceAtLeast(0).toLong(), sampleRate)
    val baseDrainMs = maxOf(remainingAudioMs, bufferMs)
    val maxDrainMs = if (baseDrainMs > Long.MAX_VALUE - 1_500L) Long.MAX_VALUE else baseDrainMs + 1_500L

    var reachedEnd = lastHead >= totalFrames
    if (reachedEnd) {
        onProgress(totalFrames)
    }
    while (!reachedEnd && !cancelled()) {
        val now = nowMs()
        if (now - startMs >= maxDrainMs) break
        val allowedStall = if (lastHead == initialHead) initialStallTimeoutMs else stallTimeoutMs
        if (now - lastAdvanceMs >= allowedStall) break

        sleepMs(pollMs)
        if (cancelled()) return false

        val head = headPosition().coerceAtLeast(0L)
        val afterSleep = nowMs()
        if (head > lastHead) {
            lastHead = head
            lastAdvanceMs = afterSleep
            if (head >= totalFrames) {
                reachedEnd = true
                onProgress(totalFrames)
                break
            }
            if (afterSleep - lastProgressMs >= 32L) {
                lastProgressMs = afterSleep
                onProgress(head)
            }
        }
    }

    if (cancelled()) return false

    if (reachedEnd && tailGraceMs > 0L) {
        val graceStartMs = nowMs()
        while (!cancelled()) {
            val remainingGrace = tailGraceMs - (nowMs() - graceStartMs)
            if (remainingGrace <= 0L) break
            sleepMs(remainingGrace.coerceAtMost(pollMs))
        }
    }
    return !cancelled()
}
