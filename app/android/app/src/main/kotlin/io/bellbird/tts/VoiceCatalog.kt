package io.bellbird.tts

/** Serialize native reads through publication so an older list cannot overwrite a
 * newer mutation. Binder only reads the last complete snapshot, without waiting. */
internal class VoiceCatalog(private val load: () -> List<VoiceEntry>?) {
    @Volatile
    var snapshot: List<VoiceEntry> = emptyList()
        private set

    @Synchronized
    fun refresh(): List<VoiceEntry> {
        load()?.let { snapshot = it.toList() }
        return snapshot
    }

    fun afterMutation(status: Int) {
        if (status == EngineBridge.STATUS_OK) refresh()
    }
}

// Resolve the default against exactly the list published in engine info.
internal fun List<VoiceEntry>.resolveVoiceId(preferred: String, requested: String? = null): String {
    if (isEmpty()) return requested?.ifBlank { null } ?: "voxcpm_default"
    if (!requested.isNullOrBlank() && any { it.voiceId == requested }) return requested
    return firstOrNull { it.voiceId == preferred }?.voiceId ?: first().voiceId
}
