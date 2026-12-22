package io.bellbird.tts

import android.os.Bundle
import android.os.Looper
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import io.bellbird.tts.speech.spokenText
import java.lang.reflect.Proxy

// Run with app_process and the mock voice engine. No audio playback or model required.
fun main() {
    @Suppress("DEPRECATION")
    if (Looper.getMainLooper() == null) Looper.prepareMainLooper()

    // A non-speakable request must finish without initializing or calling the engine.
    val calls = mutableListOf<String>()
    val callback = Proxy.newProxyInstance(
        SynthesisCallback::class.java.classLoader, arrayOf(SynthesisCallback::class.java)
    ) { _, method, _ -> calls.add(method.name); 0 } as SynthesisCallback
    val service = BellbirdTtsService()
    val synthesize = service.javaClass.getDeclaredMethod(
        "onSynthesizeText", SynthesisRequest::class.java, SynthesisCallback::class.java
    ).apply { isAccessible = true }
    synthesize.invoke(service, SynthesisRequest("🌙👩🏽‍💻", Bundle()), callback)
    check(calls == listOf("start", "done")) { calls }

    fun status(text: String): Int {
        val result = intArrayOf(-1)
        val handle = EngineBridge.nativeSynthesizeStream(text, "zh_narrator_calm", 1f, 0L, result)
        if (handle != 0L) EngineBridge.nativeStreamFree(handle)
        return result[0]
    }
    check(EngineBridge.nativeInitFromPath("mock.qtts", ".") == EngineBridge.STATUS_OK)
    // JNI UTF-16 -> RFC 3629 UTF-8 must accept supplementary emoji & CJK Ext-B characters directly.
    check(status("甲🌙乙") == EngineBridge.STATUS_OK) { "JNI rejected emoji" }
    check(status("甲𠮷乙") == EngineBridge.STATUS_OK) { "JNI rejected supplementary Han" }

    // Non-speakable fast short-circuit cases (including keycap-only emoji).
    for (emptyCase in listOf("🌙👩🏽‍💻", "❤️☺❤", "🔥\n🎉", "1️⃣ 2⃣ #️⃣ *️⃣", "====\n……", "   ")) {
        check(spokenText(emptyCase).isEmpty()) { "Expected empty for [$emptyCase]" }
    }
    // Speakable inputs (including Unicode Letter_Number/Other_Number like ① and Ⅲ) pass through
    // intact for unified Rust `text_frontend` preprocessing.
    for (passThrough in listOf("甲🌙乙", "hello🌍world", "𠮷野家🌸", "第12章，37.5℃", "①", "Ⅲ")) {
        check(spokenText(passThrough) == passThrough) { "Unexpected mutation of [$passThrough]" }
        check(status(passThrough) == EngineBridge.STATUS_OK) { "JNI rejected [$passThrough]" }
    }

    // UTF-16 grapheme boundary alignment for PreviewPlayer seek offsets.
    val sample = "前👩🏽‍💻后"
    check(spokenText(sample, 1) == "👩🏽‍💻后")
    for (offset in 2 until sample.lastIndex) check(spokenText(sample, offset) == "后")
    check(spokenText("前𠮷后", 1) == "𠮷后")
    check(spokenText("前𠮷后", 2) == "后")
    check(spokenText("前文🌙", 2).isEmpty())
    println("PASS UTF-16 offsets, empty short-circuit and RFC 3629 JNI UTF-8")
}
