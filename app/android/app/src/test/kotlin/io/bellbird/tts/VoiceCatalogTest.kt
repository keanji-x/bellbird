package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test

class VoiceCatalogTest {
    private val builtin = VoiceEntry("voxcpm_default", "内置", "zh-CN", "")
    private val custom = VoiceEntry("custom_1", "初始", "zh-CN", "")

    @Test
    fun createRenameImportAndDeletePublishImmediatelyWithoutAnotherListRead() {
        val voices = mutableListOf(builtin)
        val catalog = VoiceCatalog { voices }
        val original = catalog.refresh()

        voices.add(custom)
        catalog.afterMutation(EngineBridge.STATUS_OK)
        val created = catalog.snapshot
        assertEquals(listOf(builtin, custom), created)
        assertEquals(listOf(builtin), original)

        voices[1] = custom.copy(displayName = "改名")
        catalog.afterMutation(EngineBridge.STATUS_OK)
        assertEquals("改名", catalog.snapshot.last().displayName)
        assertEquals("初始", created.last().displayName)

        val imported = custom.copy(voiceId = "custom_2", displayName = "导入")
        voices.add(imported)
        catalog.afterMutation(EngineBridge.STATUS_OK)
        assertEquals(imported, catalog.snapshot.last())

        voices.removeAt(1)
        catalog.afterMutation(EngineBridge.STATUS_OK)
        assertEquals(listOf(builtin, imported), catalog.snapshot)
        assertEquals(builtin.voiceId, catalog.snapshot.resolveVoiceId(custom.voiceId))
    }

    @Test
    fun failedMutationsAndUnreadableListsKeepTheLastCompleteSnapshot() {
        var loaded: List<VoiceEntry>? = listOf(builtin)
        val catalog = VoiceCatalog { loaded }
        val before = catalog.refresh()
        loaded = listOf(custom)
        catalog.afterMutation(EngineBridge.STATUS_ERR_INTERNAL)
        assertSame(before, catalog.snapshot)
        loaded = null
        assertSame(before, catalog.refresh())
        loaded = emptyList()
        assertEquals(emptyList<VoiceEntry>(), catalog.refresh())
    }

    @Test
    fun engineDefaultMatchesImplicitAndUnknownRequestsEvenWhenNotFirst() {
        val voices = listOf(builtin, custom)
        assertEquals(custom.voiceId, voices.resolveVoiceId(custom.voiceId))
        assertEquals(custom.voiceId, voices.resolveVoiceId(custom.voiceId, "unknown"))
        assertEquals(builtin.voiceId, voices.resolveVoiceId(custom.voiceId, builtin.voiceId))
        assertEquals(builtin.voiceId, voices.resolveVoiceId("missing"))
        assertEquals("voxcpm_default", emptyList<VoiceEntry>().resolveVoiceId("missing"))
    }
}
