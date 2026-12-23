package io.bellbird.tts

import android.content.Context
import android.media.AudioFormat
import android.os.PowerManager
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import android.util.Log
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.Route
import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.roles.VoiceEntry
import io.bellbird.tts.roles.isSafeBuiltinAnchorId
import io.bellbird.tts.roles.isSafeCustomVoiceId
import io.bellbird.tts.speech.LanguageRegistryGen
import io.bellbird.tts.speech.ProsodyModelManager
import io.bellbird.tts.speech.SupportedLanguagesCache
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.speech.resolveEffectiveSpeechRate
import io.bellbird.tts.speech.resolveVoiceId
import io.bellbird.tts.speech.spokenText
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

/**
 * Pure-Kotlin non-blocking metadata resolution for [BellbirdTtsService].
 *
 * Kept free of Android framework / JNI static initializers so cold-start fallback invariants,
 * AOSP `setLanguage` consistency, and post-init language matching are directly verified by fast
 * JVM unit tests.
 */
internal object TtsMetadataResolver {
    // Reserved synthetic metadata aliases (must not be used as concrete `.bbvoice` IDs in model packs).
    internal const val DEFAULT_CHINESE_VOICE_ID = "zh_default"
    internal const val COLD_START_ENGLISH_VOICE_ID = "en_default"

    private val SYNTHETIC_ALIAS_VOICE_IDS: Set<String> =
        LanguageRegistryGen.allSyntheticAliasIds()

    private val LEGACY_CONCRETE_COMPAT_IDS: Set<String> = setOf(
        VoicePreferences.DEFAULT_VOICE_ID,
        "zh_story_warm",
        "zh_narrator_calm",
        "zh_youth_clear",
        "en_narrator_studio",
    )

    private val COMPAT_BUILTIN_VOICE_IDS: Set<String> =
        SYNTHETIC_ALIAS_VOICE_IDS + LEGACY_CONCRETE_COMPAT_IDS

    private fun isSafeVoiceId(id: String): Boolean =
        isSafeCustomVoiceId(id) || isSafeBuiltinAnchorId(id)

    private fun normalizePreferredVoiceId(preferredVoiceId: String): String {
        val trimmed = preferredVoiceId.trim()
        return if (isSafeVoiceId(trimmed)) trimmed else VoicePreferences.DEFAULT_VOICE_ID
    }

    private fun extractRegionSubtag(lang: String?, country: String?): String? {
        val explicit = country?.trim()?.uppercase(Locale.ROOT)?.takeIf { it.isNotEmpty() }
        if (explicit != null) return explicit
        val cleaned = lang?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        val sep = cleaned.indexOfAny(charArrayOf('-', '_'))
        if (sep < 0 || sep + 1 >= cleaned.length) return null
        val rest = cleaned.substring(sep + 1)
        val end = rest.indexOfAny(charArrayOf('-', '_'))
        val region = if (end >= 0) rest.substring(0, end) else rest
        return region.trim().uppercase(Locale.ROOT).takeIf { it.isNotEmpty() }
    }

    internal fun languageAvailability(
        lang: String?,
        country: String? = null,
        @Suppress("UNUSED_PARAMETER") variant: String? = null,
        supportedLanguages: List<String> = LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
    ): Int {
        val spec = LanguageRegistryGen.lookupByTag(lang) ?: return TextToSpeech.LANG_NOT_SUPPORTED
        val allowed = LanguageRegistryGen.normalizeSupportedLanguages(supportedLanguages)
        if (spec.code !in allowed) return TextToSpeech.LANG_NOT_SUPPORTED
        val region = extractRegionSubtag(lang, country)
        return if (region == null || region == spec.defaultRegion || region == spec.iso3166_3) {
            TextToSpeech.LANG_COUNTRY_AVAILABLE
        } else {
            TextToSpeech.LANG_AVAILABLE
        }
    }

    internal fun isSupportedLanguage(
        lang: String?,
        supportedLanguages: List<String> = LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
    ): Boolean = languageAvailability(lang, supportedLanguages = supportedLanguages) != TextToSpeech.LANG_NOT_SUPPORTED

    private fun isEnglishLanguage(lang: String?): Boolean =
        LanguageRegistryGen.canonicalCode(lang) == "en"

    private fun isEnglishVoiceId(voiceId: String): Boolean {
        val trimmed = voiceId.trim()
        return trimmed.equals("en", ignoreCase = true) ||
            trimmed.startsWith("en_", ignoreCase = true) ||
            trimmed.startsWith("en-", ignoreCase = true)
    }

    fun inferFallbackLanguageTag(voiceId: String): String {
        LanguageRegistryGen.languageByAliasId(voiceId)?.let { return it.bcp47 }
        return if (isEnglishVoiceId(voiceId)) "en-US" else "zh-CN"
    }

    /**
     * Multilingual catalogs without a dedicated built-in English voice (e.g. VoxCPM 1.5 / 2,
     * Ming 3.0, and optional `custom_*` clones) synthesize every declared language with the user's
     * active voice regardless of the voice's stored `languageTag`. Legacy multi-speaker catalogs
     * (e.g. Qwen3-TTS) ship a dedicated built-in English voice (`en_narrator_studio`) and keep
     * language-based speaker switching.
     */
    private fun usesMultilingualVoiceRouting(initializedVoices: List<VoiceEntry>): Boolean =
        initializedVoices.isNotEmpty() &&
            initializedVoices.none {
                it.voiceId in SYNTHETIC_ALIAS_VOICE_IDS ||
                    (!isSafeCustomVoiceId(it.voiceId) && it.languageTag.startsWith("en", ignoreCase = true))
            }

    private fun withDynamicLanguageAliases(
        voices: List<VoiceEntry>,
        supportedLanguages: List<String>,
    ): List<VoiceEntry> {
        val result = voices.toMutableList()
        val allowed = LanguageRegistryGen.normalizeSupportedLanguages(supportedLanguages)
        for (code in allowed) {
            val spec = LanguageRegistryGen.lookupByCode(code) ?: continue
            val aliasId = spec.syntheticAliasId
            if (result.none { it.voiceId == aliasId }) {
                result.add(
                    VoiceEntry(
                        voiceId = aliasId,
                        displayName = aliasId,
                        languageTag = spec.bcp47,
                        previewText = "",
                    ),
                )
            }
        }
        return result
    }

    private fun resolveLanguageMatchedVoice(
        initializedVoices: List<VoiceEntry>,
        preferredVoice: VoiceEntry?,
        isEnglish: Boolean,
    ): String {
        if (preferredVoice != null) {
            val prefIsEn = preferredVoice.languageTag.startsWith("en", ignoreCase = true)
            if (prefIsEn == isEnglish) return preferredVoice.voiceId
        }
        val langMatch = initializedVoices.firstOrNull {
            it.languageTag.startsWith(if (isEnglish) "en" else "zh", ignoreCase = true)
        }
        return langMatch?.voiceId ?: preferredVoice?.voiceId ?: initializedVoices.first().voiceId
    }

    fun resolveVoices(
        initializedVoices: List<VoiceEntry>,
        preferredVoiceId: String,
        supportedLanguages: List<String> = LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
    ): List<VoiceEntry> {
        // Expose stable dynamic language aliases (`zh_default`, `en_default`, `th_default`, ...)
        // in both cold and warm catalogs so cold-issued defaults always survive AOSP `setLanguage()`
        // voice-list lookup across initialization, and multilingual models track role changes.
        if (initializedVoices.isNotEmpty()) {
            return withDynamicLanguageAliases(initializedVoices, supportedLanguages)
        }
        val preferred = normalizePreferredVoiceId(preferredVoiceId)
        val ids = linkedSetOf<String>()
        for (code in LanguageRegistryGen.normalizeSupportedLanguages(supportedLanguages)) {
            LanguageRegistryGen.syntheticAliasIdFor(code)?.let(ids::add)
        }
        ids.add(preferred)
        ids.add(VoicePreferences.DEFAULT_VOICE_ID)
        return ids.map { id ->
            VoiceEntry(
                voiceId = id,
                displayName = id,
                languageTag = inferFallbackLanguageTag(id),
                previewText = "",
            )
        }
    }

    fun isValidVoiceName(
        initializedVoices: List<VoiceEntry>,
        preferredVoiceId: String,
        voiceName: String?,
        supportedLanguages: List<String> = LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
    ): Boolean {
        if (voiceName.isNullOrBlank()) return false
        if (voiceName in SYNTHETIC_ALIAS_VOICE_IDS) {
            val aliasLang = LanguageRegistryGen.languageByAliasId(voiceName)?.code ?: return false
            val allowed = LanguageRegistryGen.normalizeSupportedLanguages(supportedLanguages)
            return aliasLang in allowed
        }
        if (initializedVoices.isNotEmpty()) {
            // Honor exact catalog entries plus legacy concrete built-in compat IDs
            // that `resolveSynthesisVoiceName` maps cleanly onto an active initialized voice.
            return initializedVoices.any { it.voiceId == voiceName } ||
                voiceName in LEGACY_CONCRETE_COMPAT_IDS
        }
        val preferred = normalizePreferredVoiceId(preferredVoiceId)
        return voiceName == preferred ||
            voiceName in LEGACY_CONCRETE_COMPAT_IDS ||
            isSafeCustomVoiceId(voiceName)
    }

    fun resolveDefaultVoiceName(
        initializedVoices: List<VoiceEntry>,
        preferredVoiceId: String,
        lang: String?,
        supportedLanguages: List<String> = LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
    ): String {
        val allowed = LanguageRegistryGen.normalizeSupportedLanguages(supportedLanguages)
        // Use stable dynamic language aliases during cold start and on multilingual catalogs so
        // AOSP `setLanguage()` sees an exact locale match, never pins a stale concrete speaker into
        // `mParams`, and dynamically follows the user's active cloned/default role at synthesis time.
        if (initializedVoices.isEmpty() || usesMultilingualVoiceRouting(initializedVoices)) {
            val matched = LanguageRegistryGen.lookupByTag(lang)?.takeIf { it.code in allowed }
            if (matched != null) return matched.syntheticAliasId
            val fallbackCode = if ("zh" in allowed) "zh" else allowed.first()
            return LanguageRegistryGen.syntheticAliasIdFor(fallbackCode) ?: DEFAULT_CHINESE_VOICE_ID
        }

        val isEnglish = isEnglishLanguage(lang)
        val preferred = normalizePreferredVoiceId(preferredVoiceId)
        val preferredVoice = initializedVoices.firstOrNull { it.voiceId == preferred }
        return resolveLanguageMatchedVoice(initializedVoices, preferredVoice, isEnglish)
    }

    private fun resolveConcreteVoiceName(
        initializedVoices: List<VoiceEntry>,
        preferredVoiceId: String,
        lang: String?,
    ): String {
        val preferred = normalizePreferredVoiceId(preferredVoiceId)
        val isEnglish = isEnglishLanguage(lang)
        val preferredVoice = initializedVoices.firstOrNull { it.voiceId == preferred }

        if (usesMultilingualVoiceRouting(initializedVoices)) {
            return preferredVoice?.voiceId
                ?: initializedVoices.firstOrNull { it.voiceId == VoicePreferences.DEFAULT_VOICE_ID }?.voiceId
                ?: initializedVoices.first().voiceId
        }

        return resolveLanguageMatchedVoice(initializedVoices, preferredVoice, isEnglish)
    }

    fun resolveSynthesisVoiceName(
        initializedVoices: List<VoiceEntry>,
        preferredVoiceId: String,
        requestedVoiceName: String?,
        lang: String?,
    ): String {
        if (initializedVoices.isEmpty()) {
            // Empty-catalog fallback (e.g. voice JSON parse failure after init): preserve an
            // explicit safe concrete voice request, never leak synthetic aliases (`zh_default`,
            // `en_default`, `th_default`, ...) to Rust, and fall back to a concrete preferred/default ID.
            if (!requestedVoiceName.isNullOrBlank() &&
                requestedVoiceName !in SYNTHETIC_ALIAS_VOICE_IDS &&
                isSafeVoiceId(requestedVoiceName)
            ) {
                return requestedVoiceName
            }
            val preferred = normalizePreferredVoiceId(preferredVoiceId)
            return if (preferred in SYNTHETIC_ALIAS_VOICE_IDS) {
                VoicePreferences.DEFAULT_VOICE_ID
            } else {
                preferred
            }
        }
        if (!requestedVoiceName.isNullOrBlank() && initializedVoices.any { it.voiceId == requestedVoiceName }) {
            return requestedVoiceName
        }
        val effectiveLang = when {
            !lang.isNullOrBlank() -> lang
            !requestedVoiceName.isNullOrBlank() -> {
                LanguageRegistryGen.languageByAliasId(requestedVoiceName)?.code
                    ?: if (requestedVoiceName in COMPAT_BUILTIN_VOICE_IDS) {
                        if (isEnglishVoiceId(requestedVoiceName)) "eng" else "zho"
                    } else {
                        null
                    }
            }
            else -> null
        }
        return resolveConcreteVoiceName(initializedVoices, preferredVoiceId, effectiveLang)
    }
}

/**
 * Pure-native Android System TTS Service (~180 lines).
 *
 * IRON RULE: Never starts FlutterEngine during background audiobook playback.
 * Streams native-rate PCM16 Mono directly from Rust `libvoice_engine.so` via a reusable
 * DirectByteBuffer (200ms/chunk) with <20ms atomic `onStop()` cancellation.
 */
class BellbirdTtsService : TextToSpeechService() {
    companion object {
        private const val TAG = "BellbirdTtsService"
        private const val WAKE_LOCK_TIMEOUT_MS = 10 * 60 * 1000L // 10 min safety cap per utterance
    }

    private val cancelLock = Any()
    private val generation = AtomicInteger(0)

    @Volatile
    private var activeCancelToken: Long = 0L

    // Single reusable zero-copy DirectByteBuffer sized dynamically to current model chunkBytes
    // (supports hot-reloading between 44.1 kHz Ming and 48 kHz VoxCPM2 without overflow).
    private var directPcmBuffer: ByteBuffer = ByteBuffer.allocateDirect(0)
    private var transferBytes: ByteArray = ByteArray(0)
    private val metaBuf = IntArray(2)
    private val statusBuf = IntArray(1)

    private fun ensurePcmBuffers(requiredBytes: Int) {
        if (directPcmBuffer.capacity() != requiredBytes) {
            directPcmBuffer = ByteBuffer.allocateDirect(requiredBytes)
        }
        if (transferBytes.size != requiredBytes) {
            transferBytes = ByteArray(requiredBytes)
        }
    }

    override fun onCreate() {
        super.onCreate()
        // Warm up native engine + serialized optional prosody config off the Android main thread so binding
        // the TTS service (e.g. from Legado or system settings) never freezes the foreground UI.
        EngineBridge.triggerAsyncInit(applicationContext)
        ProsodyModelManager.syncFromPreferencesAsync(applicationContext)
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int =
        TtsMetadataResolver.languageAvailability(
            lang = lang,
            country = country,
            variant = variant,
            supportedLanguages = SupportedLanguagesCache.get(applicationContext),
        )

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        return onIsLanguageAvailable(lang, country, variant)
    }

    override fun onGetLanguage(): Array<String> = arrayOf("zho", "CHN", "")

    override fun onGetVoices(): MutableList<Voice> {
        // Non-blocking on Binder threads: read the lock-free snapshot without acquiring initLock or JNI.
        val entries = TtsMetadataResolver.resolveVoices(
            initializedVoices = EngineBridge.listCachedVoicesOrTriggerInit(applicationContext),
            preferredVoiceId = VoicePreferences.getDefaultVoiceId(applicationContext),
            supportedLanguages = SupportedLanguagesCache.get(applicationContext),
        )
        return entries.map { entry ->
            Voice(
                entry.voiceId,
                Locale.forLanguageTag(entry.languageTag),
                Voice.QUALITY_VERY_HIGH,
                Voice.LATENCY_VERY_LOW,
                false,
                emptySet(),
            )
        }.toMutableList()
    }

    override fun onIsValidVoiceName(voiceName: String?): Int {
        val valid = TtsMetadataResolver.isValidVoiceName(
            initializedVoices = EngineBridge.listCachedVoicesOrTriggerInit(applicationContext),
            preferredVoiceId = VoicePreferences.getDefaultVoiceId(applicationContext),
            voiceName = voiceName,
            supportedLanguages = SupportedLanguagesCache.get(applicationContext),
        )
        return if (valid) TextToSpeech.SUCCESS else TextToSpeech.ERROR
    }

    override fun onLoadVoice(voiceName: String?): Int = onIsValidVoiceName(voiceName)

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String {
        return TtsMetadataResolver.resolveDefaultVoiceName(
            initializedVoices = EngineBridge.listCachedVoicesOrTriggerInit(applicationContext),
            preferredVoiceId = VoicePreferences.getDefaultVoiceId(applicationContext),
            lang = lang,
            supportedLanguages = SupportedLanguagesCache.get(applicationContext),
        )
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (request == null || callback == null) return
        val myGen = generation.incrementAndGet()
        val profile = Log.isLoggable("BellbirdPerf", Log.DEBUG)
        val started = if (profile) System.nanoTime() else 0L
        val text = spokenText(request.charSequenceText?.toString().orEmpty())
        if (text.isEmpty()) {
            // No samples follow. Complete the Android callback without loading a model.
            val hz = EngineBridge.currentSnapshot()?.outputHz?.takeIf { it > 0 } ?: 24_000
            callback.start(hz, AudioFormat.ENCODING_PCM_16BIT, EngineBridge.CHANNELS)
            callback.done()
            return
        }

        val snapshot: EngineSnapshot
        val voiceId: String
        val supportsStyleControl: Boolean
        val controlPrompt: String?
        val speechRate: Float
        val cancelToken: Long
        try {
            EngineBridge.installBreadcrumb(applicationContext)
            if (EngineBridge.isCrashLoopDeferred() || !EngineBridge.ensureInitialized(applicationContext)) {
                callback.error()
                return
            }
            val loaded = EngineBridge.currentSnapshot()?.takeIf { it.outputHz > 0 }
            if (loaded == null || loaded.isMusic) {
                if (loaded?.isMusic == true) {
                    callback.error(TextToSpeech.ERROR_SERVICE)
                } else {
                    callback.error()
                }
                return
            }
            if (generation.get() != myGen) {
                callback.done()
                return
            }

            snapshot = loaded
            voiceId = TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = snapshot.voices,
                preferredVoiceId = VoicePreferences.getDefaultVoiceId(applicationContext),
                requestedVoiceName = request.voiceName,
                lang = request.language,
            )
            supportsStyleControl = snapshot.supportsStyleControl
            controlPrompt = if (supportsStyleControl) {
                VoicePreferences.resolveActiveControlPrompt(
                    applicationContext,
                    EngineBridge.listBuiltinStylePresets(),
                    voiceId,
                )
            } else {
                null
            }
            // Native style-control models (VoxCPM2) respect reader speeds cleanly in [0.5x, 1.5x]
            // via 3-zone adaptive TSM without altering user/role control prompts, while snapping
            // near-1.0x requests to exact 1.0f zero-DSP passthrough.
            speechRate = resolveEffectiveSpeechRate(request.speechRate / 100f, supportsStyleControl)
            if (generation.get() != myGen) {
                callback.done()
                return
            }
            cancelToken = EngineBridge.nativeCancelTokenNew()
        } catch (t: Throwable) {
            Diagnostics.recordInitThrowable(t)
            Log.e(TAG, "Synthesis pre-init error: ${t.javaClass.simpleName}")
            runCatching { callback.error() }
            return
        }

        var stoppedEarly = false
        synchronized(cancelLock) {
            if (generation.get() != myGen) {
                stoppedEarly = true
            } else {
                activeCancelToken = cancelToken
            }
        }
        if (stoppedEarly) {
            if (cancelToken != 0L) {
                EngineBridge.nativeCancelTokenFree(cancelToken)
            }
            callback.done()
            return
        }

        var streamHandle = 0L
        var openedUs = -1L
        var firstReadUs = -1L
        var firstAcceptedUs = -1L
        var callbackNs = 0L
        var maxCallbackNs = 0L
        var acceptedBytes = 0L
        val measurement = Diagnostics.streams.begin(Route.SYSTEM, snapshot.outputHz)
        val wakeLock = acquireSynthesisWakeLock()
        try {
            var timedOut = false
            val entered = PlaybackAdmission.npu.withPermit(
                enabled = EngineBridge.isHtpActiveIfInitialized(),
                cancelled = { generation.get() != myGen },
                onTimeout = {
                    timedOut = true
                    Log.w(TAG, "System TTS waiting for preview timed out")
                    callback.error(TextToSpeech.ERROR_SERVICE)
                },
            ) {
                try {
                    streamHandle = if (supportsStyleControl) {
                        EngineBridge.openSynthesizeStreamWithIntent(
                            text,
                            voiceId,
                            speechRate,
                            EngineBridge.INTENT_FOLLOW_SETTINGS,
                            controlPrompt,
                            cancelToken,
                            statusBuf,
                            expectedGeneration = snapshot.generation,
                        )
                    } else {
                        EngineBridge.openSynthesizeStream(
                            text,
                            voiceId,
                            speechRate,
                            cancelToken,
                            statusBuf,
                            expectedGeneration = snapshot.generation,
                        )
                    }
                    if (profile) openedUs = (System.nanoTime() - started) / 1000
                    if (statusBuf[0] == EngineBridge.STATUS_ERR_CANCELLED) {
                        measurement.outcome = Outcome.CANCELLED
                        callback.done()
                        return
                    }
                    if (streamHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                        Log.w(TAG, "synthesize_stream failed: status=${statusBuf[0]} voice=$voiceId")
                        callback.error()
                        return
                    }

                    measurement.outcome = Outcome.REJECTED
                    if (callback.start(
                            snapshot.outputHz,
                            AudioFormat.ENCODING_PCM_16BIT,
                            EngineBridge.CHANNELS,
                        ) != TextToSpeech.SUCCESS
                    ) {
                        return
                    }

                    val maxChunk = callback.maxBufferSize and -2
                    if (maxChunk < 2) { callback.error(); return }
                    ensurePcmBuffers(snapshot.chunkBytes)
                    while (true) {
                        val readStatus = EngineBridge.nativeReadPcmInto(streamHandle, directPcmBuffer, metaBuf)
                        if (readStatus == EngineBridge.STATUS_ERR_CANCELLED) {
                            measurement.outcome = Outcome.CANCELLED
                            callback.done()
                            return
                        }
                        if (readStatus != EngineBridge.STATUS_OK) {
                            measurement.outcome = Outcome.READ_FAILED
                            callback.error()
                            return
                        }

                        val bytesWritten = metaBuf[0]
                        val isFinal = metaBuf[1] != 0

                        if (bytesWritten > 0) {
                            if (profile && firstReadUs < 0) firstReadUs = (System.nanoTime() - started) / 1000
                            directPcmBuffer.position(0)
                            directPcmBuffer.get(transferBytes, 0, bytesWritten)
                            measurement.add(transferBytes, bytesWritten)

                            var offset = 0
                            while (offset < bytesWritten) {
                                val step = minOf(maxChunk, bytesWritten - offset)
                                val before = if (profile) System.nanoTime() else 0L
                                val result = callback.audioAvailable(transferBytes, offset, step)
                                if (profile) {
                                    val now = System.nanoTime()
                                    callbackNs += now - before
                                    maxCallbackNs = maxOf(maxCallbackNs, now - before)
                                    if (result == TextToSpeech.SUCCESS) {
                                        if (firstAcceptedUs < 0) firstAcceptedUs = (now - started) / 1000
                                        acceptedBytes += step
                                    }
                                }
                                if (result != TextToSpeech.SUCCESS) {
                                    measurement.outcome = Outcome.REJECTED
                                    return
                                }
                                offset += step
                            }
                        }

                        if (isFinal) {
                            measurement.outcome = if (callback.done() == TextToSpeech.SUCCESS) Outcome.DONE else Outcome.REJECTED
                            return
                        }
                    }
                } finally {
                    if (streamHandle != 0L) {
                        val handle = streamHandle
                        streamHandle = 0L
                        try {
                            measurement.capture(handle)
                        } finally {
                            EngineBridge.nativeStreamFree(handle)
                        }
                    }
                }
            }
            if (entered == null && !timedOut && generation.get() != myGen) {
                measurement.outcome = Outcome.CANCELLED
                callback.done()
            }
        } catch (e: Exception) {
            measurement.outcome = Outcome.FAILED
            Log.e(TAG, "Synthesis error: ${e.message}")
            callback.error()
        } finally {
            synchronized(cancelLock) {
                if (activeCancelToken == cancelToken) {
                    activeCancelToken = 0L
                }
            }
            if (cancelToken != 0L) {
                EngineBridge.nativeCancelTokenFree(cancelToken)
            }
            releaseWakeLock(wakeLock)
            measurement.finish(generation.get() != myGen)
            if (profile) {
                val outcome = when (measurement.outcome) {
                    Outcome.CANCELLED -> "cancel"
                    Outcome.REJECTED -> "rejected"
                    Outcome.DONE -> "done"
                    else -> "incomplete"
                }
                val elapsedUs = (System.nanoTime() - started) / 1000
                Log.d("BellbirdPerf", "chars=${text.codePointCount(0, text.length)} rate=$speechRate " +
                    "open_us=$openedUs read1_us=$firstReadUs accepted1_us=$firstAcceptedUs " +
                    "callback_us=${callbackNs / 1000} max_callback_us=${maxCallbackNs / 1000} " +
                    "bytes=$acceptedBytes total_us=$elapsedUs outcome=$outcome")
            }
        }
    }

    override fun onStop() {
        synchronized(cancelLock) {
            generation.incrementAndGet()
            // Keep the raw handle borrowed until the atomic native cancel returns.
            val token = activeCancelToken
            if (token != 0L) EngineBridge.nativeCancel(token)
        }
    }

    override fun onDestroy() {
        onStop()
        super.onDestroy()
    }

    private fun acquireSynthesisWakeLock(): PowerManager.WakeLock? = try {
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Bellbird:TtsSynthesis")?.apply {
            setReferenceCounted(false)
            acquire(WAKE_LOCK_TIMEOUT_MS)
        }
    } catch (e: Exception) {
        Log.w(TAG, "WakeLock acquire skipped: ${e.message}")
        null
    }

    private fun releaseWakeLock(wakeLock: PowerManager.WakeLock?) {
        try {
            if (wakeLock?.isHeld == true) wakeLock.release()
        } catch (_: Exception) {}
    }
}
