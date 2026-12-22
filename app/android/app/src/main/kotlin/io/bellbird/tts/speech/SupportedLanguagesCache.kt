package io.bellbird.tts.speech

import android.content.Context

/**
 * Pure-Kotlin lock-free cache of the active model's declared BCP-47 primary language codes.
 *
 * Intentionally has zero JNI / `EngineBridge` references so cold-start metadata callers
 * (`CheckVoiceDataActivity`, `BellbirdTtsService.onIsLanguageAvailable`) never trigger
 * `System.loadLibrary("voice_engine")` synchronously on Activity/Binder threads.
 */
object SupportedLanguagesCache {
    @Volatile
    private var liveSnapshot: List<String>? = null

    fun get(context: Context): List<String> =
        liveSnapshot
            ?: VoicePreferences.getLastSupportedLanguages(context)
            ?: LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES

    fun getSnapshotOrDefault(): List<String> =
        liveSnapshot ?: LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES

    fun publish(languages: Iterable<String>, context: Context? = null): List<String> {
        val normalized = LanguageRegistryGen.normalizeSupportedLanguages(languages)
        liveSnapshot = normalized
        if (context != null) {
            VoicePreferences.setLastSupportedLanguages(context, normalized)
        }
        return normalized
    }

    fun invalidate(context: Context? = null) {
        liveSnapshot = null
        if (context != null) {
            VoicePreferences.setLastSupportedLanguages(context, null)
        }
    }
}
