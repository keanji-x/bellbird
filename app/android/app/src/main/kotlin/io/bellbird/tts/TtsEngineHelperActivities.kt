package io.bellbird.tts

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech
import io.bellbird.tts.speech.LanguageRegistryGen
import io.bellbird.tts.speech.SupportedLanguagesCache

/**
 * Responds to Android's CHECK_TTS_DATA query so System TTS Settings & reading apps
 * (Legado / WeRead) immediately recognize the active model's offline languages.
 * Reads [SupportedLanguagesCache] directly without loading `libvoice_engine.so`.
 */
class CheckVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val availableVoices = SupportedLanguagesCache.get(applicationContext)
            .mapNotNull(LanguageRegistryGen::androidVoiceTagFor)
            .ifEmpty { listOf("zho-CHN", "eng-USA") }
        val resultIntent = Intent().apply {
            putStringArrayListExtra(
                TextToSpeech.Engine.EXTRA_AVAILABLE_VOICES,
                ArrayList(availableVoices),
            )
            putStringArrayListExtra(
                TextToSpeech.Engine.EXTRA_UNAVAILABLE_VOICES,
                arrayListOf(),
            )
        }
        setResult(TextToSpeech.Engine.CHECK_VOICE_DATA_PASS, resultIntent)
        finish()
    }
}

/**
 * Responds to System TTS Settings' "Play Sample" button with a clean literary line.
 */
class GetSampleTextActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val lang = intent?.getStringExtra("language")
        val sample = LanguageRegistryGen.sampleTextFor(lang)
        val resultIntent = Intent().apply {
            putExtra(TextToSpeech.Engine.EXTRA_SAMPLE_TEXT, sample)
        }
        setResult(RESULT_OK, resultIntent)
        finish()
    }
}
