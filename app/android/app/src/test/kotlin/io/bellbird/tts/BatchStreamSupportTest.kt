package io.bellbird.tts

import io.bellbird.tts.roles.StylePresetEntry
import io.bellbird.tts.speech.BatchMode
import io.bellbird.tts.speech.BatchStreamLimits
import io.bellbird.tts.speech.BatchStreamValidator
import io.bellbird.tts.speech.BatchStylePresetMeta
import io.bellbird.tts.speech.BatchValidationResult
import io.bellbird.tts.speech.PackedAlignmentEncoder
import io.bellbird.tts.speech.PlaybackRunwayTracker
import io.bellbird.tts.speech.PreviewStartResolution
import io.bellbird.tts.speech.RawBatchItem
import io.bellbird.tts.speech.RawBatchRequest
import io.bellbird.tts.speech.RmsPauseScanner
import io.bellbird.tts.speech.SafeCancelToken
import io.bellbird.tts.speech.SlicePcmWriter
import io.bellbird.tts.speech.ValidatedBatchItem
import io.bellbird.tts.speech.ValidatedBatchRequest
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.speech.resolveEffectiveSpeechRate
import io.bellbird.tts.speech.resolvePreviewStartRequest
import io.bellbird.tts.speech.spokenText
import io.bellbird.tts.speech.toBatchStylePresetMeta
import io.bellbird.tts.speech.useStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.OutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class BatchStreamSupportTest {

    @Test
    fun streamRange_spansWavesButStopsAtStyleEmptyAndSessionBoundaries() {
        val items = MutableList(19) { ValidatedBatchItem(it, "token$it", "朗读", "朗读", null) }
        items[13] = items[13].copy(effectiveControl = "轻声")
        items[16] = items[16].copy(spokenText = "")
        assertEquals(0..12, BatchStreamValidator.planStreamRange(items, 0, BatchMode.AUTO))
        assertEquals(5..12, BatchStreamValidator.planStreamRange(items, 5, BatchMode.AUTO))
        assertEquals(IntRange.EMPTY, BatchStreamValidator.planStreamRange(items, 10, BatchMode.AUTO))
        assertEquals(14..15, BatchStreamValidator.planStreamRange(items, 14, BatchMode.BATCH4))
        assertEquals(IntRange.EMPTY, BatchStreamValidator.planStreamRange(items, 16, BatchMode.AUTO))
        assertEquals(17..18, BatchStreamValidator.planStreamRange(items, 17, BatchMode.BATCH4))
        assertEquals(IntRange.EMPTY, BatchStreamValidator.planStreamRange(items, 0, BatchMode.LOW_LATENCY))
        assertEquals(IntRange.EMPTY, BatchStreamValidator.planStreamRange(items, 0, BatchMode.AUTO.forVoice("custom_test")))
    }


    // -------------------------------------------------------------------------
    // 1. SafeCancelToken concurrency & UAF elimination tests
    // -------------------------------------------------------------------------

    @Test
    fun safeCancelToken_preCancelledInstallFreesImmediately() {
        val cancelledTokens = mutableListOf<Long>()
        val freedTokens = mutableListOf<Long>()
        val guard = SafeCancelToken(
            cancelFn = { cancelledTokens.add(it) },
            freeFn = { freedTokens.add(it) },
        )

        assertTrue(guard.cancel())
        assertFalse(guard.cancel()) // idempotent
        assertFalse(guard.install(42L))
        assertEquals(emptyList<Long>(), cancelledTokens)
        assertEquals(listOf(42L), freedTokens)
    }

    @Test
    fun safeCancelToken_concurrentCancelAndReleaseNeverUseAfterFree() {
        val iterations = 400
        val uafDetected = AtomicBoolean(false)
        val doubleFreeDetected = AtomicBoolean(false)
        val pool = Executors.newFixedThreadPool(2)
        try {
            for (i in 1..iterations) {
                val live = ConcurrentHashMap<Long, Boolean>()
                val tokenPtr = i.toLong()
                live[tokenPtr] = true

                val guard = SafeCancelToken(
                    cancelFn = { tok ->
                        // Must ONLY be called while tok is still live!
                        if (live[tok] != true) {
                            uafDetected.set(true)
                        }
                    },
                    freeFn = { tok ->
                        val prev = live.remove(tok)
                        if (prev != true) {
                            doubleFreeDetected.set(true)
                        }
                    },
                )
                assertTrue(guard.install(tokenPtr))

                val start = CountDownLatch(1)
                val done = CountDownLatch(2)
                pool.execute {
                    start.await()
                    guard.cancel()
                    done.countDown()
                }
                pool.execute {
                    start.await()
                    guard.release(tokenPtr)
                    done.countDown()
                }
                start.countDown()
                assertTrue(done.await(5, TimeUnit.SECONDS))
                assertTrue("Token must be freed", live.isEmpty())
            }
        } finally {
            pool.shutdownNow()
        }

        assertFalse("Detected cancel() after free() (UAF)!", uafDetected.get())
        assertFalse("Detected double-free!", doubleFreeDetected.get())
    }

    // -------------------------------------------------------------------------
    // 2. PlaybackRunwayTracker tests
    // -------------------------------------------------------------------------

    @Test
    fun playbackRunwayTracker_computesExactRunwayAndReactstoFastPlayback() {
        val nowNs = AtomicLong(1_000_000_000L)
        val tracker = PlaybackRunwayTracker(
            sampleRate = 24_000,
            clockNs = { nowNs.get() },
        )

        // Initially 0 runway
        assertEquals(0.0, tracker.bufferedSeconds(), 1e-6)

        // Produce 10 seconds of 24kHz audio (240,000 samples)
        tracker.onSamplesProduced(240_000L)
        // Client reports consumed=24,000 (1s) at 1.0x -> 9.0s remaining runway
        tracker.reportProgress(consumedSamples = 24_000L, playbackRate = 1.0f)
        assertEquals(9.0, tracker.bufferedSeconds(), 1e-6)

        // Client speeds up to 2.0x -> same 216,000 samples now equal only 4.5s wall time!
        tracker.reportProgress(consumedSamples = 24_000L, playbackRate = 2.0f)
        assertEquals(4.5, tracker.bufferedSeconds(), 1e-6)

        // Advance wall clock by 1.0s without a new report -> conservatively extrapolates 2.0x drain -> 3.5s
        nowNs.addAndGet(1_000_000_000L)
        assertEquals(3.5, tracker.bufferedSeconds(), 1e-3)

        // Client pauses (playbackRate = 0f) with unconsumed audio. Only the native scheduler decides batch width.
        tracker.reportProgress(consumedSamples = 100_000L, playbackRate = 0f)
        assertEquals(Double.POSITIVE_INFINITY, tracker.bufferedSeconds(), 0.0)
    }

    @Test
    fun playbackRunwayTracker_wallClockFallbackMeasuresAlreadyScaledPcmAtRealTime() {
        val nowNs = AtomicLong(10_000_000_000L)
        val tracker = PlaybackRunwayTracker(
            sampleRate = 24_000,
            clockNs = { nowNs.get() },
        )

        // Emit 8.0s of already time-scaled 24kHz PCM -> 8.0s real wall-clock runway (no double division).
        tracker.onSamplesProduced(8L * 24_000L)
        assertEquals(8.0, tracker.bufferedSeconds(), 1e-6)

        nowNs.addAndGet(3_000_000_000L)
        assertEquals(5.0, tracker.bufferedSeconds(), 1e-3)
    }

    @Test
    fun resolveEffectiveSpeechRate_clampsAppliesDeadbandAndHandlesStyleControl() {
        // Style-control models (VoxCPM2): [0.5, 1.5] with ±0.03 deadband around 1.0.
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.2f, supportsStyleControl = true), 1e-6f)
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.5f, supportsStyleControl = true), 1e-6f)
        assertEquals(0.96f, resolveEffectiveSpeechRate(0.96f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(0.98f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.0f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.02f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.04f, resolveEffectiveSpeechRate(1.04f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.25f, resolveEffectiveSpeechRate(1.25f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(1.5f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(2.0f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(2.5f, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NaN, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.POSITIVE_INFINITY, supportsStyleControl = true), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NEGATIVE_INFINITY, supportsStyleControl = true), 1e-6f)

        // Non-style-control models (e.g. Ming 3.0): [0.5, fallbackMaxRate] with ±0.03 unity deadband.
        assertEquals(0.5f, resolveEffectiveSpeechRate(-1.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.2f, supportsStyleControl = false), 1e-6f)
        assertEquals(0.5f, resolveEffectiveSpeechRate(0.5f, supportsStyleControl = false), 1e-6f)
        assertEquals(0.96f, resolveEffectiveSpeechRate(0.96f, supportsStyleControl = false), 1e-6f)
        assertEquals(0.969f, resolveEffectiveSpeechRate(0.969f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(0.97f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(0.98f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.02f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(1.03f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.031f, resolveEffectiveSpeechRate(1.031f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.04f, resolveEffectiveSpeechRate(1.04f, supportsStyleControl = false), 1e-6f)
        assertEquals(1.5f, resolveEffectiveSpeechRate(1.5f, supportsStyleControl = false), 1e-6f)
        assertEquals(2.0f, resolveEffectiveSpeechRate(2.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(2.5f, resolveEffectiveSpeechRate(2.5f, supportsStyleControl = false), 1e-6f)
        assertEquals(2.5f, resolveEffectiveSpeechRate(3.0f, supportsStyleControl = false), 1e-6f)
        assertEquals(
            2.0f,
            resolveEffectiveSpeechRate(2.5f, supportsStyleControl = false, fallbackMaxRate = BatchStreamLimits.MAX_SPEECH_RATE),
            1e-6f,
        )
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NaN, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.POSITIVE_INFINITY, supportsStyleControl = false), 1e-6f)
        assertEquals(1.0f, resolveEffectiveSpeechRate(Float.NEGATIVE_INFINITY, supportsStyleControl = false), 1e-6f)
    }

    // -------------------------------------------------------------------------
    // 3. Request validation, DoS caps, and per-item style wave grouping
    // -------------------------------------------------------------------------

    private val testPresets = mapOf(
        "natural" to "",
        "fast_crisp" to "语速很快，紧凑利落",
        "calm_warm" to "语气温和舒缓",
    )

    private fun simpleSpoken(text: String): String {
        val trimmed = text.trim()
        return if (trimmed.any { it.isLetterOrDigit() }) trimmed else ""
    }

    private fun baseRawRequest(
        items: List<RawBatchItem> = listOf(RawBatchItem(1, "t1", "你好世界。", "")),
        voiceId: String = "voxcpm_default",
        speechRate: Double = 1.0,
        stylePresetId: String = "",
        controlPrompt: String = "",
        batchMode: String = "auto",
        interItemPauseMs: Long = 0L,
        detectPauses: Boolean = false,
    ) = RawBatchRequest(
        sessionId = "s1",
        voiceId = voiceId,
        speechRate = speechRate,
        stylePresetId = stylePresetId,
        controlPrompt = controlPrompt,
        interItemPauseMs = interItemPauseMs,
        detectPauses = detectPauses,
        batchMode = batchMode,
        legacyPreferBatch4 = null,
        warmupVoiceFirst = true,
        items = items,
    )

    @Test
    fun validator_enforcesDosCapsAndRejectsInvalidInputs() {
        // Empty items
        val emptyRes = BatchStreamValidator.validate(
            baseRawRequest(items = emptyList()),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(emptyRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (emptyRes as BatchValidationResult.Invalid).errorCode)

        // > 256 items
        val tooMany = List(257) { RawBatchItem(it + 1, "", "hi", "") }
        val tooManyRes = BatchStreamValidator.validate(
            baseRawRequest(items = tooMany),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(tooManyRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_TOO_MANY_ITEMS, (tooManyRes as BatchValidationResult.Invalid).errorCode)

        // > 2000 chars in a single item
        val longItem = listOf(RawBatchItem(1, "", "a".repeat(2001), ""))
        val longItemRes = BatchStreamValidator.validate(
            baseRawRequest(items = longItem),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(longItemRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (longItemRes as BatchValidationResult.Invalid).errorCode)

        // > 65536 total chars across items (33 * 2000 = 66000)
        val tooMuchText = List(33) { RawBatchItem(it + 1, "", "a".repeat(2000), "") }
        val totalRes = BatchStreamValidator.validate(
            baseRawRequest(items = tooMuchText),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(totalRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (totalRes as BatchValidationResult.Invalid).errorCode)

        // Non-finite speechRate
        for (badRate in listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            val rateRes = BatchStreamValidator.validate(
                baseRawRequest(speechRate = badRate),
                testPresets,
                extractSpokenText = ::simpleSpoken,
            )
            assertTrue(rateRes is BatchValidationResult.Invalid)
            assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (rateRes as BatchValidationResult.Invalid).errorCode)
        }

        // Unknown stylePresetId rejected explicitly (never silent fallback)
        val badPresetRes = BatchStreamValidator.validate(
            baseRawRequest(stylePresetId = "does_not_exist"),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(badPresetRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (badPresetRes as BatchValidationResult.Invalid).errorCode)

        // Invalid batchMode rejected
        val badModeRes = BatchStreamValidator.validate(
            baseRawRequest(batchMode = "turbo_invalid"),
            testPresets,
            extractSpokenText = ::simpleSpoken,
        )
        assertTrue(badModeRes is BatchValidationResult.Invalid)
        assertEquals(BatchStreamLimits.ERR_INVALID_REQUEST, (badModeRes as BatchValidationResult.Invalid).errorCode)
    }

    @Test
    fun validator_honorsPerItemStyleAndSplitsBatch4WavesAtStyleAndEmptyBoundaries() {
        val raw = baseRawRequest(
            stylePresetId = "calm_warm",
            items = listOf(
                RawBatchItem(1, "a", "第一句", ""),              // inherits calm_warm
                RawBatchItem(2, "b", "第二句", ""),              // inherits calm_warm
                RawBatchItem(3, "c", "第三句", "fast_crisp"),    // overrides -> style boundary!
                RawBatchItem(4, "d", "第四句", "fast_crisp"),    // matches item 3
                RawBatchItem(5, "e", "...", "fast_crisp"),       // non-speakable -> wave stops!
                RawBatchItem(6, "f", "第六句", "低沉紧张"),       // custom control prompt
                RawBatchItem(7, "g", "第七句", "natural"),       // resets back to neutral null
            ),
            speechRate = 2.5, // clamped to 2.0
            interItemPauseMs = 5000, // clamped to 2000
        )

        val valid = (BatchStreamValidator.validate(
            raw,
            testPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request

        assertEquals(2.0f, valid.speechRate, 1e-6f)
        assertEquals(2000, valid.interItemPauseMs)
        assertFalse(valid.detectPauses)
        assertEquals("语气温和舒缓", valid.items[0].effectiveControl)
        assertEquals("语气温和舒缓", valid.items[1].effectiveControl)
        assertEquals("语速很快，紧凑利落", valid.items[2].effectiveControl)
        assertEquals("语速很快，紧凑利落", valid.items[3].effectiveControl)
        assertEquals("", valid.items[4].spokenText)
        assertEquals("低沉紧张", valid.items[5].effectiveControl)
        assertNull(valid.items[6].effectiveControl)

        // Wave 1 starts at 0 -> groups [0..1] only, stopping at style boundary index 2!
        assertEquals(0..1, BatchStreamValidator.planNextBatch4Wave(valid.items, 0, 4))
        // Wave 2 starts at 2 -> groups [2..3] only, stopping at empty item index 4!
        assertEquals(2..3, BatchStreamValidator.planNextBatch4Wave(valid.items, 2, 4))
        // Index 4 is non-speakable -> empty range (handled as 0-sample utterance)
        assertTrue(BatchStreamValidator.planNextBatch4Wave(valid.items, 4, 4).isEmpty())
        // Index 5 has custom control, index 6 is neutral -> single-item range [5..5]
        assertEquals(5..5, BatchStreamValidator.planNextBatch4Wave(valid.items, 5, 4))
    }

    // -------------------------------------------------------------------------
    // 4. RmsPauseScanner cross-chunk remainder carryover tests
    // -------------------------------------------------------------------------

    @Test
    fun rmsPauseScanner_crossChunkRemainderCarryoverMatchesContiguousBuffer() {
        // Build 600ms of PCM16 @ 24kHz:
        //   0..200ms: strong sine wave (speech)
        //   200..340ms: 140ms silence (7 windows >= 4 MIN_PAUSE_WINDOWS -> valley midpoint ~270ms)
        //   340..600ms: strong sine wave (speech)
        val totalSamples = (24_000 * 600) / 1000
        val pcm = ByteArray(totalSamples * 2)
        for (i in 0 until totalSamples) {
            val ms = i * 1000.0 / 24_000.0
            val amp = if (ms in 200.0..340.0) {
                0.0
            } else {
                0.35 * sin(2.0 * PI * 300.0 * i / 24_000.0)
            }
            val s = (amp * 32767.0).toInt().coerceIn(-32768, 32767)
            pcm[i * 2] = (s and 0xFF).toByte()
            pcm[i * 2 + 1] = ((s shr 8) and 0xFF).toByte()
        }

        // Reference: single contiguous feed
        val fullScanner = RmsPauseScanner(24_000)
        fullScanner.feed(pcm, 0, pcm.size)
        val fullPauses = fullScanner.finish()
        assertEquals(1, fullPauses.size)
        assertTrue("Expected pause near 270ms, got ${fullPauses[0]}", fullPauses[0] in 250..290)

        // Chunked with awkward unaligned sizes smaller than WINDOW_BYTES (960B): 333, 501, 111, 700...
        val chunkSizes = intArrayOf(333, 501, 111, 700, 959, 2, 417)
        val chunkedScanner = RmsPauseScanner(24_000)
        var offset = 0
        var cIdx = 0
        while (offset < pcm.size) {
            val step = minOf(chunkSizes[cIdx % chunkSizes.size], pcm.size - offset)
            chunkedScanner.feed(pcm, offset, step)
            offset += step
            cIdx++
        }
        val chunkedPauses = chunkedScanner.finish()

        assertArrayEquals(
            "Cross-chunk remainder carryover must match contiguous RMS scan exactly",
            fullPauses,
            chunkedPauses,
        )
    }

    // -------------------------------------------------------------------------
    // 5. Designed-voice baked prompt suppression & preset-only voiceId resolution
    // -------------------------------------------------------------------------

    @Test
    fun toBatchStylePresetMeta_exposesEmptyDeliveryControlForDesignedAndPreservesClonesAndBuiltins() {
        val designedEntry = StylePresetEntry(
            id = "role1",
            displayName = "低沉旁白",
            controlPrompt = " (沉稳低声) ",
            description = "设计角色",
            isCustom = true,
            sourceId = "custom_0123456789abcdef",
            sourceIsDesigned = true,
        )
        val cloneEntry = StylePresetEntry(
            id = "clone1",
            displayName = "克隆主播",
            controlPrompt = "沉稳低声",
            description = "克隆角色",
            isCustom = true,
            sourceId = "custom_fedcba9876543210",
            sourceIsDesigned = false,
        )
        val builtinEntry = StylePresetEntry(
            id = "fast_crisp",
            displayName = "紧凑利落",
            controlPrompt = "语速很快，紧凑利落",
            description = "",
            isCustom = false,
        )

        assertNull(VoicePreferences.effectiveDeliveryPrompt(designedEntry))
        assertEquals("沉稳低声", VoicePreferences.effectiveDeliveryPrompt(cloneEntry))
        assertEquals("语速很快，紧凑利落", VoicePreferences.effectiveDeliveryPrompt(builtinEntry))

        val designedMeta = designedEntry.toBatchStylePresetMeta()
        assertEquals("", designedMeta.deliveryPrompt)
        assertEquals("custom_0123456789abcdef", designedMeta.sourceId)
        assertTrue(designedMeta.sourceIsDesigned)
        assertEquals("沉稳低声", designedMeta.bakedPrompt)

        val cloneMeta = cloneEntry.toBatchStylePresetMeta()
        assertEquals("沉稳低声", cloneMeta.deliveryPrompt)
        assertEquals("custom_fedcba9876543210", cloneMeta.sourceId)
        assertFalse(cloneMeta.sourceIsDesigned)
        assertNull(cloneMeta.bakedPrompt)

        val builtinMeta = builtinEntry.toBatchStylePresetMeta()
        assertEquals("语速很快，紧凑利落", builtinMeta.deliveryPrompt)
        assertNull(builtinMeta.sourceId)
        assertFalse(builtinMeta.sourceIsDesigned)
        assertNull(builtinMeta.bakedPrompt)
    }

    @Test
    fun validator_designedRoleSuppressesBakedPromptRoundTripAndResolvesPresetVoiceId() {
        val designedVoiceId = "custom_0123456789abcdef"
        val cloneVoiceId = "custom_fedcba9876543210"
        val designedMeta = BatchStylePresetMeta(
            id = "role1",
            deliveryPrompt = "",
            sourceId = designedVoiceId,
            sourceIsDesigned = true,
            bakedPrompt = "沉稳低声",
        )
        val cloneMeta = BatchStylePresetMeta(
            id = "clone1",
            deliveryPrompt = "沉稳低声",
            sourceId = cloneVoiceId,
            sourceIsDesigned = false,
            bakedPrompt = null,
        )
        val knownPresets = mapOf(
            "natural" to BatchStylePresetMeta(id = "natural", deliveryPrompt = ""),
            "role1" to designedMeta,
            "clone1" to cloneMeta,
        )

        // 1. Preset-only with blank voiceId -> resolves voiceId to role1's sourceId and suppresses control.
        val presetOnly = (BatchStreamValidator.validate(
            raw = baseRawRequest(voiceId = "", stylePresetId = "role1"),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals(designedVoiceId, presetOnly.voiceId)
        assertNull(presetOnly.items[0].effectiveControl)

        // 2. Echoing baked prompt in session controlPrompt -> suppressed to null.
        val echoedSession = (BatchStreamValidator.validate(
            raw = baseRawRequest(voiceId = designedVoiceId, controlPrompt = " (沉稳低声) "),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertNull(echoedSession.items[0].effectiveControl)

        // 3. Echoing baked prompt in items[0].style -> suppressed to null, and B=4 wave groups with style="".
        val echoedItem = (BatchStreamValidator.validate(
            raw = baseRawRequest(
                voiceId = designedVoiceId,
                items = listOf(
                    RawBatchItem(1, "a", "第一句", "沉稳低声"),
                    RawBatchItem(2, "b", "第二句", ""),
                ),
            ),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertNull(echoedItem.items[0].effectiveControl)
        assertNull(echoedItem.items[1].effectiveControl)
        assertEquals(0..1, BatchStreamValidator.planNextBatch4Wave(echoedItem.items, 0, 4))

        // 4. Distinct delivery instruction on designed voice -> preserved in session and per-item style.
        val distinctSession = (BatchStreamValidator.validate(
            raw = baseRawRequest(voiceId = designedVoiceId, controlPrompt = "语速轻快"),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals("语速轻快", distinctSession.items[0].effectiveControl)

        val distinctItem = (BatchStreamValidator.validate(
            raw = baseRawRequest(
                voiceId = designedVoiceId,
                items = listOf(
                    RawBatchItem(1, "a", "第一句", "语速轻快"),
                    RawBatchItem(2, "b", "第二句", "沉稳低声"),
                ),
            ),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals("语速轻快", distinctItem.items[0].effectiveControl)
        assertNull(distinctItem.items[1].effectiveControl)
        assertEquals(0..0, BatchStreamValidator.planNextBatch4Wave(distinctItem.items, 0, 4))

        // 5. Cloned role (sourceIsDesigned=false) preserves "沉稳低声" in preset, session, and item style.
        val clonePresetOnly = (BatchStreamValidator.validate(
            raw = baseRawRequest(voiceId = "", stylePresetId = "clone1"),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals(cloneVoiceId, clonePresetOnly.voiceId)
        assertEquals("沉稳低声", clonePresetOnly.items[0].effectiveControl)

        val cloneSession = (BatchStreamValidator.validate(
            raw = baseRawRequest(voiceId = cloneVoiceId, controlPrompt = "沉稳低声"),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals("沉稳低声", cloneSession.items[0].effectiveControl)

        val cloneItem = (BatchStreamValidator.validate(
            raw = baseRawRequest(
                voiceId = cloneVoiceId,
                items = listOf(RawBatchItem(1, "a", "第一句", "沉稳低声")),
            ),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals("沉稳低声", cloneItem.items[0].effectiveControl)

        // 6. Post-resolveVoiceId suppression when raw.voiceId was blank and later resolved to a designed default voice.
        val blankVoiceRaw = (BatchStreamValidator.validate(
            raw = baseRawRequest(
                voiceId = "",
                items = listOf(
                    RawBatchItem(1, "a", "第一句", "沉稳低声"),
                    RawBatchItem(2, "b", "第二句", ""),
                    RawBatchItem(3, "c", "第三句", "语速轻快"),
                ),
            ),
            knownPresets = knownPresets,
            extractSpokenText = ::simpleSpoken,
        ) as BatchValidationResult.Valid).request
        assertEquals("", blankVoiceRaw.voiceId)
        assertEquals("沉稳低声", blankVoiceRaw.items[0].effectiveControl)

        val afterResolve = BatchStreamValidator.suppressBakedDesignedPrompts(
            items = blankVoiceRaw.items,
            resolvedVoiceId = designedVoiceId,
            knownPresets = knownPresets.values,
        )
        assertNull(afterResolve[0].effectiveControl)
        assertNull(afterResolve[1].effectiveControl)
        assertEquals("语速轻快", afterResolve[2].effectiveControl)
        assertEquals(0..1, BatchStreamValidator.planNextBatch4Wave(afterResolve, 0, 4))

        // Resolving to a non-designed voice keeps "沉稳低声" untouched.
        val afterResolveClone = BatchStreamValidator.suppressBakedDesignedPrompts(
            items = blankVoiceRaw.items,
            resolvedVoiceId = cloneVoiceId,
            knownPresets = knownPresets.values,
        )
        assertEquals("沉稳低声", afterResolveClone[0].effectiveControl)
    }

    @Test
    fun resolvePreviewStartRequest_handlesPresetVoiceIdAndBakedPromptSuppression() {
        val designedVoiceId = "custom_0123456789abcdef"
        val cloneVoiceId = "custom_fedcba9876543210"
        val allPresets = listOf(
            StylePresetEntry(
                id = "natural",
                displayName = "标准自然",
                controlPrompt = "",
                isCustom = false,
            ),
            StylePresetEntry(
                id = "role_designed",
                displayName = "低沉旁白",
                controlPrompt = "沉稳低声",
                isCustom = true,
                sourceId = designedVoiceId,
                sourceIsDesigned = true,
            ),
            StylePresetEntry(
                id = "role_clone",
                displayName = "克隆主播",
                controlPrompt = "沉稳低声",
                isCustom = true,
                sourceId = cloneVoiceId,
                sourceIsDesigned = false,
            ),
        )

        // 1. Preset-only with blank/null voiceId resolves to the non-active role's sourceId.
        val designedPresetRes = resolvePreviewStartRequest(
            requestedVoiceId = null,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = null,
            stylePresetId = "role_designed",
            voiceDesign = false,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals(designedVoiceId, designedPresetRes.voiceId)
        assertEquals("", designedPresetRes.controlPromptOverride)
        assertFalse(designedPresetRes.voiceDesign)

        val clonePresetRes = resolvePreviewStartRequest(
            requestedVoiceId = "   ",
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = null,
            stylePresetId = "role_clone",
            voiceDesign = false,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals(cloneVoiceId, clonePresetRes.voiceId)
        assertEquals("沉稳低声", clonePresetRes.controlPromptOverride)
        assertFalse(clonePresetRes.voiceDesign)

        // 2. Built-in preset with empty sourceId falls back to defaultVoiceId.
        val builtinPresetRes = resolvePreviewStartRequest(
            requestedVoiceId = null,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = null,
            stylePresetId = "natural",
            voiceDesign = false,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals("voxcpm_default", builtinPresetRes.voiceId)
        assertEquals("", builtinPresetRes.controlPromptOverride)

        // 3. Unknown preset returns UnknownPreset.
        val unknownRes = resolvePreviewStartRequest(
            requestedVoiceId = null,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = null,
            stylePresetId = "missing_preset",
            voiceDesign = false,
            allPresets = allPresets,
        )
        assertEquals(PreviewStartResolution.UnknownPreset("missing_preset"), unknownRes)

        // 4. Explicit prompt matching baked designed prompt with voiceDesign=false -> suppressed to "".
        val echoedExplicit = resolvePreviewStartRequest(
            requestedVoiceId = designedVoiceId,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = " (沉稳低声) ",
            stylePresetId = null,
            voiceDesign = false,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals(designedVoiceId, echoedExplicit.voiceId)
        assertEquals("", echoedExplicit.controlPromptOverride)
        assertFalse(echoedExplicit.voiceDesign)

        // 5. Explicit distinct delivery prompt on designed voice -> preserved.
        val distinctExplicit = resolvePreviewStartRequest(
            requestedVoiceId = designedVoiceId,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = "语速轻快",
            stylePresetId = null,
            voiceDesign = false,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals("语速轻快", distinctExplicit.controlPromptOverride)
        assertFalse(distinctExplicit.voiceDesign)

        // 6. Explicit prompt with voiceDesign=true -> kept intact even if text matches a saved role.
        val voiceDesignExplicit = resolvePreviewStartRequest(
            requestedVoiceId = designedVoiceId,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = "沉稳低声",
            stylePresetId = null,
            voiceDesign = true,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals("沉稳低声", voiceDesignExplicit.controlPromptOverride)
        assertTrue(voiceDesignExplicit.voiceDesign)

        // 7. Explicit prompt on cloned role -> preserved.
        val cloneExplicit = resolvePreviewStartRequest(
            requestedVoiceId = cloneVoiceId,
            defaultVoiceId = "voxcpm_default",
            explicitPrompt = "沉稳低声",
            stylePresetId = null,
            voiceDesign = false,
            allPresets = allPresets,
        ) as PreviewStartResolution.Ready
        assertEquals("沉稳低声", cloneExplicit.controlPromptOverride)
        assertFalse(cloneExplicit.voiceDesign)
    }

    private fun validate(raw: RawBatchRequest): ValidatedBatchRequest =
        (BatchStreamValidator.validate(raw, testPresets, extractSpokenText = { spokenText(it) })
            as BatchValidationResult.Valid).request

    @Test
    fun leadingTrimUsesOriginalUtf16WithoutRewritingSpokenText() {
        val inputs = listOf(
            " " + "甲".repeat(64), "\t　[甲😀乙](url)  ", "  ！！！甲", "  𠮷e\u0301", "！！", "  ", "1️⃣",
        )
        val request = validate(baseRawRequest(items = inputs.mapIndexed { i, text -> RawBatchItem(i, "", text, "") }))
        assertEquals(listOf(1, 2, 2, 2, 0, 0, 0), request.items.map { it.leadingTrimUtf16 })
        assertEquals(
            listOf("甲".repeat(64), "[甲😀乙](url)", "！！！甲", "𠮷e\u0301", "", "", ""),
            request.items.map { it.spokenText },
        )
        request.items.forEachIndexed { i, item ->
            assertEquals(inputs[i], item.rawText)
            assertEquals(spokenText(inputs[i]), item.spokenText)
        }
        val repeated = "abc  abc "
        assertEquals(5, ValidatedBatchItem(1, "", repeated, spokenText(repeated, 3), null).leadingTrimUtf16)
    }

    @Test
    fun customVoicePinsSessionToSingleEvenForForcedBatch4() {
        for (mode in BatchMode.entries) {
            assertEquals(BatchMode.LOW_LATENCY, mode.forVoice("custom_17b29_04"))
            assertEquals(mode, mode.forVoice("voxcpm_default"))
        }
    }

    @Test
    fun pauseOverridesClampIndependentlyAndZeroNeverInherits() {
        val raw = baseRawRequest(
            items = listOf(null, 0, -1, 280, 2500).mapIndexed { i, ms -> RawBatchItem(i, "", "甲", "", ms) },
            interItemPauseMs = 120,
        )
        val request = validate(raw)
        assertTrue(request.hasExplicitPausePolicy)
        assertNull(request.leadingPauseMs)
        assertEquals(listOf(null, 0, 0, 280, 2000), request.items.map { it.pauseAfterMs })
        assertEquals(listOf(120, 0, 0, 280, 2000), request.items.map(request::effectivePauseMs))
        assertEquals(2000, validate(raw.copy(leadingPauseMs = Int.MAX_VALUE)).leadingPauseMs)
        assertEquals(0, validate(raw.copy(leadingPauseMs = -5)).leadingPauseMs)
    }

    private data class RenderedSlice(val starts: List<Long>, val samples: Long, val bytes: ByteArray)

    // Drive the production writer with split speech writes. A nonempty input may still
    // synthesize zero frames, so sample counts here are independent of spokenText.
    private fun render(raw: RawBatchRequest, vararg frames: Int): RenderedSlice {
        val request = validate(raw)
        val runway = PlaybackRunwayTracker(24_000)
        val output = ByteArrayOutputStream()
        val writer = SlicePcmWriter(request, output, runway, 24_000)
        assertEquals(request.items.size, frames.size)
        val starts = frames.mapIndexed { i, count ->
            if (count > 0) writer.beforeFirstPcm()
            val start = writer.totalSamplesWritten
            if (count > 0) {
                writer.write(byteArrayOf(1, 1), 2)
                if (count > 1) {
                    val tail = ByteArray((count - 1) * 2) { 1 }
                    writer.write(tail, tail.size)
                }
            }
            assertEquals(count.toLong(), writer.totalSamplesWritten - start)
            writer.afterMapped(i, count.toLong())
            assertEquals(writer.totalSamplesWritten, runway.producedSamples())
            assertEquals(writer.totalSamplesWritten * 2L, output.size().toLong())
            start
        }
        output.flush()
        return RenderedSlice(starts, writer.totalSamplesWritten, output.toByteArray())
    }

    @Test
    fun legacyWritesBeforeEmptySuccessorButExplicitZeroDefersUntilSpeech() {
        val legacy = baseRawRequest(
            items = listOf(RawBatchItem(1, "", "甲", ""), RawBatchItem(2, "", "！！", "")),
            interItemPauseMs = 120,
        )
        assertFalse(validate(legacy).hasExplicitPausePolicy)
        assertEquals(listOf(0L, 2980L), render(legacy, 100, 0).starts)
        val explicit = legacy.copy(leadingPauseMs = 0)
        assertTrue(validate(explicit).hasExplicitPausePolicy)
        assertEquals(listOf(0L, 100L), render(explicit, 100, 0).starts)
        assertEquals(100L, render(explicit, 100, 0).samples)
        val withSpeech = explicit.copy(items = explicit.items + RawBatchItem(3, "", "乙", ""))
        assertEquals(listOf(0L, 100L, 2980L), render(withSpeech, 100, 0, 20).starts)
    }

    @Test
    fun leadingPauseSkipsZeroFrameSynthesisAndExplicitItemZeroSuppressesSessionPause() {
        val raw = baseRawRequest(
            items = listOf(
                RawBatchItem(1, "", "零帧", "", 900),
                RawBatchItem(2, "", "甲", "", 0),
                RawBatchItem(3, "", "乙", "", 9999),
                RawBatchItem(4, "", "丙", "", 100),
            ),
            interItemPauseMs = 120,
        ).copy(leadingPauseMs = 280)
        val slice = render(raw, 0, 100, 10, 1)
        assertEquals(listOf(0L, 6720L, 6820L, 54830L), slice.starts)
        assertEquals(54831L, slice.samples)
    }

    @Test
    fun emptyContinuationDoesNotPrewriteAtChapterEndOrConsumeSameChapterCarry() {
        val a = RawBatchItem(1, "", "甲", "", 280)
        val empty = RawBatchItem(2, "", "！！", "", 900)
        val b = RawBatchItem(3, "", "乙", "", 1999)
        for (firstItems in listOf(listOf(a), listOf(a, empty))) {
            val first = render(baseRawRequest(items = firstItems), *IntArray(firstItems.size) { if (it == 0) 100 else 0 })
            assertEquals(100L, first.samples)
            // Reed carries the last audible item's pause through the all-empty slice.
            val vacant = render(baseRawRequest(listOf(empty)).copy(leadingPauseMs = 280), 0)
            assertEquals(listOf(0L), vacant.starts)
            assertEquals(0L, vacant.samples)
            val chapterEnd = first.bytes + vacant.bytes
            assertEquals(200, chapterEnd.size)
            val newChapter = render(baseRawRequest(listOf(b)).copy(leadingPauseMs = 0), 20)
            assertEquals(listOf(0L), newChapter.starts) // 10,800 interchapter frames belong only to Reed
            val sameChapter = render(baseRawRequest(listOf(b)).copy(leadingPauseMs = 280), 20)
            assertEquals(listOf(6720L), sameChapter.starts)
            assertEquals(6740L, sameChapter.samples)
            val unsplit = render(baseRawRequest(listOf(a, empty, empty, b)), 100, 0, 0, 20)
            assertEquals(listOf(0L, 100L, 100L, 6820L), unsplit.starts)
            assertEquals(unsplit.starts.last(), first.samples + vacant.samples + sameChapter.starts.single())
            assertEquals(unsplit.samples, first.samples + vacant.samples + sameChapter.samples)
            assertArrayEquals(unsplit.bytes, chapterEnd + sameChapter.bytes)
            assertArrayEquals(ByteArray(6720 * 2), sameChapter.bytes.copyOfRange(0, 6720 * 2))
        }
    }

    @Test
    fun interItemPauseClampsBeforeNarrowingAndIsInherited() {
        for ((raw, expected) in listOf(
            Long.MIN_VALUE to 0, -2147483649L to 0, 0L to 0, 320L to 320,
            2001L to 2000, 2147483648L to 2000, Long.MAX_VALUE to 2000,
        )) {
            val request = validate(baseRawRequest(interItemPauseMs = raw).copy(leadingPauseMs = 0))
            assertEquals(expected, request.interItemPauseMs)
            assertEquals(expected, request.effectivePauseMs(request.items.single()))
        }
    }

    private enum class Failure { LEADING, PCM, LEGACY_PAUSE, FLUSH, CLOSE, NONE }
    private enum class Stop { ACTIVE, CANCELLED, REPLACED }

    @Test
    fun pipeFailuresAndCancellationAreTerminalForBothStreamSizes() {
        for (owners in listOf(1, 4)) {
            for (failure in Failure.entries) {
                for (stop in Stop.entries) {
                    checkPipe(owners, failure, stop)
                }
            }
        }
    }

    @Test
    fun nativeReadErrorReturnsThroughBothCleanupScopesWithoutAnotherCallback() {
        val events = mutableListOf<String>()
        val guard = SafeCancelToken(cancelFn = {}, freeFn = { events.add("token") })
        val pipe = object : OutputStream() {
            override fun write(b: Int) = error("unexpected write")
            override fun close() {
                events.add("close")
                throw IOException("close")
            }
        }
        val writer = SlicePcmWriter(validate(baseRawRequest()), pipe, PlaybackRunwayTracker(24_000), 24_000)
        fun runSession() {
            writer.stream(
                isStopped = { false },
                onError = { _, _ -> events.add("pipe error") },
                onCompleted = { events.add("completed") },
            ) {
                guard.useStream<Unit>(91L, open = { 1L }, free = { events.add("stream") }) {
                    events.add("native error")
                    return
                }
            }
        }
        runSession()
        assertEquals(listOf("native error", "stream", "token", "close"), events)
    }

    private fun checkPipe(owners: Int, failure: Failure, stop: Stop) {
        val case = "owners=$owners, failure=$failure, stop=$stop"
        val events = mutableListOf<String>()
        val freed = mutableListOf<Long>()
        val guard = SafeCancelToken(cancelFn = {}, freeFn = { freed.add(it) })
        var replaced = false
        fun stopIfRequested() {
            when (stop) {
                Stop.CANCELLED -> guard.cancel()
                Stop.REPLACED -> replaced = true
                Stop.ACTIVE -> Unit
            }
        }

        val legacy = failure == Failure.LEGACY_PAUSE
        val raw = baseRawRequest(
            items = List(maxOf(2, owners)) { RawBatchItem(it, "", "甲", "") },
            batchMode = if (owners == 1) "low_latency" else "batch4",
            interItemPauseMs = 1,
        ).copy(leadingPauseMs = if (legacy) null else 1)
        val output = object : OutputStream() {
            var writes = 0
            override fun write(b: Int) = error("expected block writes")
            override fun write(b: ByteArray, off: Int, len: Int) {
                writes++
                if ((failure == Failure.LEADING && writes == 1) ||
                    (failure == Failure.PCM && writes == 3) || (legacy && len == 48)
                ) {
                    stopIfRequested()
                    throw IOException(failure.name)
                }
            }

            override fun flush() {
                stopIfRequested()
                if (failure == Failure.FLUSH) throw IOException(failure.name)
            }

            override fun close() {
                events.add("close")
                // A broken pipe can fail again on close.
                if (failure != Failure.NONE) throw IOException("CLOSE")
            }
        }
        val runway = PlaybackRunwayTracker(24_000)
        val writer = SlicePcmWriter(validate(raw), output, runway, 24_000)
        writer.stream(
            isStopped = { guard.isCancelled() || replaced },
            onError = { code, error -> events.add("error:$code:${error.message}") },
            onCompleted = { events.add("completed:$it") },
        ) {
            guard.useStream(token = 91L, open = { owners.toLong() }, free = { freed.add(it) }) {
                repeat(owners) { index ->
                    writer.beforeFirstPcm()
                    writer.write(byteArrayOf(1, 1), 2)
                    writer.write(byteArrayOf(2, 2), 2)
                    // B=4 maps each owner before releasing the batch handle.
                    if (owners == 4) writer.afterMapped(index, 2L)
                }
            }
            if (owners == 1) writer.afterMapped(0, 2L)
        }

        val samples = when (failure) {
            Failure.LEADING -> 0L
            Failure.PCM -> 25L
            Failure.LEGACY_PAUSE -> 2L
            else -> owners * 26L
        }
        val expected = when {
            stop != Stop.ACTIVE -> listOf("close")
            failure == Failure.NONE -> listOf("close", "completed:$samples")
            failure == Failure.CLOSE -> listOf("close", "error:1005:CLOSE")
            else -> listOf("error:1005:${failure.name}", "close")
        }
        assertEquals(case, expected, events)
        assertEquals(case, listOf(owners.toLong(), 91L), freed)
        assertEquals(case, samples, writer.totalSamplesWritten)
        assertEquals(case, samples, runway.producedSamples())
    }

    @Test
    fun alignmentRequiresMatchingModeEncodingPauseDetectionAndScreenPolicy() {
        val raw = baseRawRequest(detectPauses = true).copy(
            alignmentMode = "word_dsp", alignmentEncoding = "packed_frames_v1", alignmentPolicy = "screen_on_only",
        )
        assertTrue(validate(raw).enablesAlignment { true })
        assertFalse(validate(raw).enablesAlignment { false })
        assertTrue(validate(raw.copy(alignmentPolicy = null)).enablesAlignment { false })
        for (missing in listOf(
            raw.copy(alignmentMode = null), raw.copy(alignmentEncoding = null),
            raw.copy(alignmentMode = "word_ctc"), raw.copy(alignmentEncoding = "packed_int32_v1"),
            raw.copy(detectPauses = false), baseRawRequest(),
        )) {
            assertFalse(validate(missing).enablesAlignment { error("should short-circuit") })
        }
    }

    @Test
    fun alignmentPacksExactHeaderAndBothLimitsOrFallsBackWithoutTruncation() {
        val pauses = IntArray(128) { it }
        val tokens = IntArray(384 * 3)
        for (i in 0 until 384) {
            tokens[3 * i] = (i shl 16) or (i + 1)
            tokens[3 * i + 1] = i * 10
            tokens[3 * i + 2] = (i + 1) * 10
        }
        val packed = PackedAlignmentEncoder.encode(pauses, tokens, 384, 3840, 24_000)
        assertEquals(1284, packed.size)
        assertArrayEquals(intArrayOf(-0x42420101, 1, 128, 384) + pauses + tokens, packed)
        assertSame(pauses, PackedAlignmentEncoder.encode(pauses, tokens + intArrayOf(1, 2, 3), 385, 4000, 24_000))
        val extraPause = pauses + 128
        assertSame(extraPause, PackedAlignmentEncoder.encode(extraPause, tokens, 384, 3840, 24_000))
        assertArrayEquals(
            intArrayOf(-0x42420101, 1, 0, 1, 1, 0, 240000),
            PackedAlignmentEncoder.encode(intArrayOf(), intArrayOf(1, 0, 240000), 1, 240000, 24_000),
        )
    }

    @Test
    fun emptyMalformedOrOutOfBoundsTokensKeepOriginalRmsPauses() {
        val pauses = intArrayOf(1, 2)
        for (bad in listOf(
            null, intArrayOf(), intArrayOf(1, 2), intArrayOf(1, 0, 0), intArrayOf(1, -1, 1),
            intArrayOf(3, 0, 10), intArrayOf(1, 0, 101), intArrayOf(1, 0, 5, 1, 5, 10),
            intArrayOf(1, 0, 5, 0x10002, 4, 10),
        )) {
            assertSame(pauses, PackedAlignmentEncoder.encode(pauses, bad, 2, 100, 24_000))
        }
        for (bad in listOf(intArrayOf(-1), intArrayOf(2, 1), intArrayOf(5))) {
            assertSame(bad, PackedAlignmentEncoder.encode(bad, intArrayOf(1, 0, 1), 1, 100, 24_000))
        }
    }

    @Test
    fun nativeRateClocksMeasureTheSamePlaybackTime() {
        for (rate in listOf(24_000, 44_100, 48_000)) {
            val tracker = PlaybackRunwayTracker(rate) { 0L }
            tracker.onSamplesProduced(4L * rate)
            tracker.reportProgress(rate.toLong(), 1f)
            assertEquals(3.0, tracker.bufferedSeconds(), 0.001)

            val silence = ByteArray(rate / 5)
            val tone = ByteArray(rate / 5) { 0x40 }
            val scanner = RmsPauseScanner(rate)
            scanner.feed(tone)
            scanner.feed(silence)
            scanner.feed(tone)
            assertArrayEquals(intArrayOf(150), scanner.finish())

            val pauses = intArrayOf(100)
            val frames = rate / 10 - 1
            val packed = PackedAlignmentEncoder.encode(
                pauses, intArrayOf(1, 0, frames), 1, frames.toLong(), rate,
            )
            assertSame(pauses, packed)
        }
    }
}
