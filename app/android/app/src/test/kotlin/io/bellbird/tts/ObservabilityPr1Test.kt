package io.bellbird.tts

import io.bellbird.tts.diagnostics.AbortHint
import io.bellbird.tts.diagnostics.AgeBucket
import io.bellbird.tts.diagnostics.CrashLoopGuard
import io.bellbird.tts.diagnostics.CrashLoopRecord
import io.bellbird.tts.diagnostics.EngineFacts
import io.bellbird.tts.diagnostics.EnvironmentFacts
import io.bellbird.tts.diagnostics.Exit
import io.bellbird.tts.diagnostics.ExitHistoryEntry
import io.bellbird.tts.diagnostics.ExitMatch
import io.bellbird.tts.diagnostics.FaultAddrClass
import io.bellbird.tts.diagnostics.ModelFamily
import io.bellbird.tts.diagnostics.NativeCrashSummary
import io.bellbird.tts.diagnostics.NativeCrashTraceCache
import io.bellbird.tts.diagnostics.NativeFrameSummary
import io.bellbird.tts.diagnostics.NativeLib
import io.bellbird.tts.diagnostics.NativeTraceState
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.Phase
import io.bellbird.tts.diagnostics.RawExitCandidate
import io.bellbird.tts.diagnostics.RecoveryState
import io.bellbird.tts.diagnostics.Route
import io.bellbird.tts.diagnostics.StreamFacts
import io.bellbird.tts.diagnostics.Target
import io.bellbird.tts.diagnostics.TombstoneParser
import io.bellbird.tts.diagnostics.Verdict
import io.bellbird.tts.diagnostics.attributeExitCandidates
import io.bellbird.tts.diagnostics.classifyNativeLib
import io.bellbird.tts.diagnostics.diagnosticSnapshot
import io.bellbird.tts.diagnostics.isNamedNativeLib
import io.bellbird.tts.diagnostics.readSubReasonReflective
import io.bellbird.tts.diagnostics.resolveNativeTraceState
import io.bellbird.tts.diagnostics.selectNativeTraceCandidates
import io.bellbird.tts.diagnostics.selectPreviousBootExit
import io.bellbird.tts.diagnostics.verdict
import io.bellbird.tts.engine.BellbirdApplication
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.Assert.*
import org.junit.Test

class ObservabilityPr1Test {
    private fun writeVarint(out: ByteArrayOutputStream, value: Long) {
        var v = value
        while ((v and 0x7FL.inv()) != 0L) {
            out.write(((v and 0x7FL) or 0x80L).toInt())
            v = v ushr 7
        }
        out.write((v and 0x7FL).toInt())
    }

    private fun writeTag(out: ByteArrayOutputStream, field: Int, wireType: Int) {
        writeVarint(out, ((field shl 3) or wireType).toLong())
    }

    private fun writeBytesField(out: ByteArrayOutputStream, field: Int, payload: ByteArray) {
        writeTag(out, field, 2)
        writeVarint(out, payload.size.toLong())
        out.write(payload)
    }

    private fun writeStringField(out: ByteArrayOutputStream, field: Int, value: String) {
        writeBytesField(out, field, value.toByteArray(Charsets.UTF_8))
    }

    private fun writeVarintField(out: ByteArrayOutputStream, field: Int, value: Long) {
        writeTag(out, field, 0)
        writeVarint(out, value)
    }

    private fun frameBytes(relPc: Long, fileName: String, buildId: String? = null): ByteArray {
        val b = ByteArrayOutputStream()
        writeVarintField(b, 1, relPc)
        writeStringField(b, 6, fileName)
        if (buildId != null) writeStringField(b, 8, buildId)
        return b.toByteArray()
    }

    private fun threadEntry(tid: Long, frames: List<ByteArray>): ByteArray {
        val thread = ByteArrayOutputStream()
        for (f in frames) writeBytesField(thread, 4, f)
        val entry = ByteArrayOutputStream()
        writeVarintField(entry, 1, tid)
        writeBytesField(entry, 2, thread.toByteArray())
        return entry.toByteArray()
    }

    private fun buildSyntheticTombstone(
        tid: Long,
        signal: Int,
        siCode: Int?,
        hasFaultAddr: Boolean,
        faultAddr: Long?,
        abortMsg: String?,
        threads: List<Pair<Long, List<ByteArray>>>,
        threadsBeforeTid: Boolean = false,
    ): ByteArray {
        val root = ByteArrayOutputStream()
        if (threadsBeforeTid) {
            for ((k, fs) in threads) writeBytesField(root, 16, threadEntry(k, fs))
        }
        writeVarintField(root, 6, tid)
        val sig = ByteArrayOutputStream()
        writeVarintField(sig, 1, signal.toLong())
        if (siCode != null) writeVarintField(sig, 3, siCode.toLong())
        if (hasFaultAddr) writeVarintField(sig, 8, 1L)
        if (faultAddr != null) writeVarintField(sig, 9, faultAddr)
        writeBytesField(root, 10, sig.toByteArray())
        if (abortMsg != null) writeStringField(root, 14, abortMsg)
        writeStringField(root, 99, "/secret/user/path/mapping")
        if (!threadsBeforeTid) {
            for ((k, fs) in threads) writeBytesField(root, 16, threadEntry(k, fs))
        }
        return root.toByteArray()
    }

    @Test fun p0UnnamedLibsRedactRelPcAndBuildIdAtBothParseAndRenderLayers() {
        val crashFrames = listOf(
            frameBytes(0x1111L, "/data/app/~~abc/com.private.app/lib/arm64/libsecret.so", "1111111111111111"),
            frameBytes(0x2222L, "/system/lib64/libsecret_sys.so", "2222222222222222"),
            frameBytes(0x3333L, "/vendor/lib64/libvendor_secret.so", "3333333333333333"),
            frameBytes(0x4444L, "[anon:libc_malloc]", "4444444444444444"),
            frameBytes(0x5555L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so", "0123456789abcdefdeadbeef"),
            frameBytes(0x6666L, "/system/lib64/libarticle.so", "6666666666666666"),
            frameBytes(0x7777L, "/vendor/lib64/libaputest.so", "7777777777777777"),
            frameBytes(0x8888L, "/system/lib64/libc++_extra_custom.so", "8888888888888888"),
        )
        val bytes = buildSyntheticTombstone(
            tid = 777L,
            signal = 11,
            siCode = -6,
            hasFaultAddr = true,
            faultAddr = 0x28L,
            abortMsg = "INeuronService denied",
            threads = listOf(777L to crashFrames),
        )
        val parsed = TombstoneParser.parse(ByteArrayInputStream(bytes), ExitMatch.EXACT)
        assertEquals(8, parsed.frames.size)
        for ((idx, expectedLib) in listOf(
            NativeLib.APP_OTHER,
            NativeLib.SYSTEM_OTHER,
            NativeLib.VENDOR_OTHER,
            NativeLib.UNKNOWN,
        ).withIndex()) {
            assertFalse(isNamedNativeLib(expectedLib))
            assertEquals(expectedLib, parsed.frames[idx].lib)
            assertNull("parse layer must clear relPc for $expectedLib", parsed.frames[idx].relPc)
            assertNull("parse layer must clear buildId for $expectedLib", parsed.frames[idx].buildIdPrefix)
        }
        assertTrue(isNamedNativeLib(NativeLib.LITERT_MTK_COMPILER))
        assertEquals(0x5555L, parsed.frames[4].relPc)
        assertEquals(0x0123456789abcdefL, parsed.frames[4].buildIdPrefix)
        // Strict prefix rules: libarticle.so, libaputest.so, libc++_extra_custom.so must NOT spoof named libs.
        assertEquals(NativeLib.SYSTEM_OTHER, parsed.frames[5].lib)
        assertNull(parsed.frames[5].relPc)
        assertNull(parsed.frames[5].buildIdPrefix)
        assertEquals(NativeLib.VENDOR_OTHER, parsed.frames[6].lib)
        assertNull(parsed.frames[6].relPc)
        assertNull(parsed.frames[6].buildIdPrefix)
        assertEquals(NativeLib.SYSTEM_OTHER, parsed.frames[7].lib)
        assertNull(parsed.frames[7].relPc)
        assertNull(parsed.frames[7].buildIdPrefix)

        // Render-layer double guard: even if constructed directly with values, unnamed libs MUST redact.
        val forged = NativeCrashSummary(
            state = NativeTraceState.AVAILABLE,
            match = ExitMatch.EXACT,
            signal = 11,
            sigCode = 1,
            frames = listOf(
                NativeFrameSummary(NativeLib.APP_OTHER, 0xAAAA, 0xBBBB),
                NativeFrameSummary(NativeLib.SYSTEM_OTHER, 0xCCCC, 0xDDDD),
                NativeFrameSummary(NativeLib.VENDOR_OTHER, 0xEEEE, 0xFFFF),
                NativeFrameSummary(NativeLib.UNKNOWN, 0x1234, 0x5678),
            ),
        )
        val env = EnvironmentFacts(
            coreCode = 40202,
            sdk = 37,
            processBits = 64,
            pageBytes = 4096,
            target = Target.LITERT_NPU,
            cdspVisible = false,
            previousExit = Exit.CRASH_NATIVE,
            htpActive = false,
            batch4 = false,
            defaultAnchor = true,
            nativeTraceState = NativeTraceState.AVAILABLE,
            nativeCrash = forged,
        )
        val report = diagnosticSnapshot(env, EngineFacts(), emptyList()).report
        assertTrue(report.contains("f0 lib=APP_OTHER rel_pc=unknown build_id=unknown"))
        assertTrue(report.contains("f1 lib=SYSTEM_OTHER rel_pc=unknown build_id=unknown"))
        assertTrue(report.contains("f2 lib=VENDOR_OTHER rel_pc=unknown build_id=unknown"))
        assertTrue(report.contains("f3 lib=UNKNOWN rel_pc=unknown build_id=unknown"))
    }

    @Test fun proto3OmittedZeroDefaultsPreserveNullFaultAddrAndSiUserCode() {
        val bytes = buildSyntheticTombstone(
            tid = 10L,
            signal = 11,
            siCode = null, // proto3 omits default 0 (SI_USER)
            hasFaultAddr = true,
            faultAddr = null, // proto3 omits default 0 (NULL pointer deref)
            abortMsg = null,
            threads = emptyList(),
        )
        val parsed = TombstoneParser.parse(ByteArrayInputStream(bytes))
        assertEquals(NativeTraceState.AVAILABLE, parsed.state)
        assertEquals(0, parsed.sigCode)
        assertEquals(FaultAddrClass.NULL, parsed.faultAddrClass)
        assertEquals(0, parsed.faultOffset)
    }

    @Test fun tombstoneParserMatchesTidOutOfOrderAndRejectsGzip() {
        val otherThreadFrames = listOf(frameBytes(0x9999L, "/system/lib64/libc.so", "aaaaaaaaaaaaaaaa"))
        val crashFrames = mutableListOf(
            frameBytes(0x1234L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so", "0123456789abcdefdeadbeef"),
            frameBytes(0x2345L, "/data/app/~~abc/io.bellbird.tts/lib/arm64/libvoice_plugin_litert.so", "abcdef0123456789"),
        )
        repeat(15) { i -> crashFrames.add(frameBytes(0x3000L + i, "/system/lib64/libart.so")) }
        val bytes = buildSyntheticTombstone(
            tid = 777L,
            signal = 11,
            siCode = -6,
            hasFaultAddr = true,
            faultAddr = 0x28L,
            abortMsg = "INeuronService denied secret=/data/user/0/foo",
            threads = listOf(111L to otherThreadFrames, 777L to crashFrames),
            threadsBeforeTid = true,
        )
        val parsed = TombstoneParser.parse(ByteArrayInputStream(bytes), ExitMatch.CORRELATED)
        assertEquals(NativeTraceState.AVAILABLE, parsed.state)
        assertEquals(ExitMatch.CORRELATED, parsed.match)
        assertEquals(-6, parsed.sigCode)
        assertEquals(FaultAddrClass.NEAR_NULL, parsed.faultAddrClass)
        assertEquals(0x28, parsed.faultOffset)
        assertEquals(AbortHint.NEURON_SERVICE, parsed.abortHint)
        assertEquals(12, parsed.frames.size)

        val highAddr = buildSyntheticTombstone(10L, 11, 1, true, 0x00007f1234567890L, null, emptyList())
        val highParsed = TombstoneParser.parse(ByteArrayInputStream(highAddr))
        assertEquals(FaultAddrClass.OTHER, highParsed.faultAddrClass)
        assertNull(highParsed.faultOffset)

        val noAddr = buildSyntheticTombstone(10L, 6, -6, false, 0x28L, null, emptyList())
        val noAddrParsed = TombstoneParser.parse(ByteArrayInputStream(noAddr))
        assertEquals(FaultAddrClass.ABSENT, noAddrParsed.faultAddrClass)
        assertNull(noAddrParsed.faultOffset)

        val gzipLike = byteArrayOf(0x1F, 0x8B.toByte(), 0x08, 0x00, 0x00)
        assertEquals(NativeTraceState.INVALID, TombstoneParser.parse(ByteArrayInputStream(gzipLike)).state)
        assertEquals(NativeTraceState.NO_TRACE, TombstoneParser.parse(ByteArrayInputStream(ByteArray(0))).state)
        assertEquals(
            NativeTraceState.TRUNCATED,
            TombstoneParser.parse(ByteArrayInputStream(highAddr), maxBytes = highAddr.size - 1).state,
        )
    }

    @Test fun fourTierExitAttributionChecksBootIdAndRole() {
        val exactSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 99L)
        val sameVerOldBoot = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 77L)
        val wrongRole = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 99L, role = 9)
        val oldVer = BellbirdApplication.encodeProcessStateSummary(coreCode = 40201, bootId = 99L)
        fun cand(exit: Exit, pid: Int, ts: Long, summary: ByteArray?) = RawExitCandidate(
            entry = ExitHistoryEntry(exit, exit.codeOrZero(), 0, ageBucket = AgeBucket.LT_1M),
            pid = pid,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = ts,
            summaryBytes = summary,
            openTrace = null,
        )

        val attributed = attributeExitCandidates(
            listOf(
                cand(Exit.CRASH, 100, 50_000L, exactSummary),
                cand(Exit.CRASH, 101, 49_000L, sameVerOldBoot),
                cand(Exit.CRASH, 102, 48_000L, wrongRole),
                cand(Exit.CRASH_NATIVE, 100, 49_500L, null),
                cand(Exit.CRASH_NATIVE, 200, 49_500L, oldVer),
            ),
            expectedCoreCode = 40202,
            expectedBootId = 99L,
        )
        assertEquals(ExitMatch.EXACT, attributed[0].entry.match)
        assertEquals(ExitMatch.SAME_VERSION, attributed[1].entry.match)
        assertEquals(ExitMatch.UNATTRIBUTED, attributed[2].entry.match)
        assertEquals(ExitMatch.CORRELATED, attributed[3].entry.match)
        assertEquals(ExitMatch.UNATTRIBUTED, attributed[4].entry.match)

        val ordered = selectNativeTraceCandidates(attributed)
        assertEquals(ExitMatch.CORRELATED, ordered.first().entry.match)
    }

    private fun Exit.codeOrZero(): Int = ordinal

    @Test fun traceCacheSkipsNullStreamsWithoutBurningQuotaAndNotifiesListener() {
        NativeCrashTraceCache.resetForTest()
        val done = CountDownLatch(1)
        val unsub = NativeCrashTraceCache.addListener { done.countDown() }
        try {
            val validTombstone = buildSyntheticTombstone(
                tid = 55L,
                signal = 11,
                siCode = 1,
                hasFaultAddr = true,
                faultAddr = 0x28L,
                abortMsg = null,
                threads = listOf(55L to listOf(frameBytes(0x100L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so"))),
            )
            val c1 = RawExitCandidate(ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0), 1, 1, "p", 3000L, null, openTrace = { null })
            val c2 = RawExitCandidate(ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0), 2, 1, "p", 2000L, null, openTrace = { null })
            val c3 = RawExitCandidate(ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0), 3, 1, "p", 1000L, null, openTrace = {
                ByteArrayInputStream(validTombstone)
            })
            val candidates = listOf(c1, c2, c3)
            val expectedKey = NativeCrashTraceCache.computeCacheKey(candidates)
            NativeCrashTraceCache.scheduleParseIfNeeded(candidates)
            assertTrue("expected completion listener", done.await(3, TimeUnit.SECONDS))
            assertEquals(false, NativeCrashTraceCache.observedTraceAvailability(c1))
            assertEquals(false, NativeCrashTraceCache.observedTraceAvailability(c2))
            assertEquals(true, NativeCrashTraceCache.observedTraceAvailability(c3))
            assertNull(NativeCrashTraceCache.current(NativeCrashTraceCache.computeCacheKey(candidates, expectedBootId = 1L)))
            assertEquals(NativeTraceState.AVAILABLE, NativeCrashTraceCache.current(expectedKey)?.state)
            assertEquals(NativeLib.LITERT_MTK_COMPILER, NativeCrashTraceCache.current(expectedKey)?.frames?.firstOrNull()?.lib)
        } finally {
            unsub()
            NativeCrashTraceCache.resetForTest()
        }
    }

    @Test fun traceCacheClearsStaleEntryOnEmptyCandidatesAndRejectsMismatchedKey() {
        NativeCrashTraceCache.resetForTest()
        val done = CountDownLatch(1)
        val unsub = NativeCrashTraceCache.addListener { done.countDown() }
        try {
            val validTombstone = buildSyntheticTombstone(
                tid = 9L,
                signal = 11,
                siCode = 1,
                hasFaultAddr = true,
                faultAddr = 0x10L,
                abortMsg = null,
                threads = listOf(9L to listOf(frameBytes(0x100L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so"))),
            )
            val oldCand = RawExitCandidate(ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0), 10, 1, "p", 1000L, null, openTrace = {
                ByteArrayInputStream(validTombstone)
            })
            val oldKey = NativeCrashTraceCache.computeCacheKey(listOf(oldCand), expectedBootId = 100L)
            NativeCrashTraceCache.scheduleParseIfNeeded(listOf(oldCand), expectedBootId = 100L)
            assertTrue("expected completion listener", done.await(3, TimeUnit.SECONDS))
            assertEquals(NativeTraceState.AVAILABLE, NativeCrashTraceCache.current(oldKey)?.state)

            // Different boot id produces a distinct key and must NOT return the stale trace.
            val newBootKey = NativeCrashTraceCache.computeCacheKey(listOf(oldCand), expectedBootId = 200L)
            assertNull(NativeCrashTraceCache.current(newBootKey))

            // Empty candidate list overwrites cache with NO_TRACE bound to the empty key.
            val emptyKey = NativeCrashTraceCache.computeCacheKey(emptyList(), expectedBootId = 200L)
            NativeCrashTraceCache.scheduleParseIfNeeded(emptyList(), expectedBootId = 200L)
            assertNull(NativeCrashTraceCache.current(oldKey))
            assertEquals(NativeTraceState.NO_TRACE, NativeCrashTraceCache.current(emptyKey)?.state)
        } finally {
            unsub()
            NativeCrashTraceCache.resetForTest()
        }
    }

    @Test fun exactCorrelatedNativeCrashBeatsOlderSameVersionAndStructuralKeysAvoidCollisions() {
        NativeCrashTraceCache.resetForTest()
        val exactSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 999L)
        val oldSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 111L)
        val sig11Tombstone = buildSyntheticTombstone(
            tid = 11L,
            signal = 11,
            siCode = 1,
            hasFaultAddr = true,
            faultAddr = 0x28L,
            abortMsg = null,
            threads = listOf(11L to listOf(frameBytes(0x100L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so"))),
        )
        val sig6Tombstone = buildSyntheticTombstone(
            tid = 6L,
            signal = 6,
            siCode = -6,
            hasFaultAddr = false,
            faultAddr = 0L,
            abortMsg = null,
            threads = listOf(6L to listOf(frameBytes(0x200L, "/system/lib64/libc.so"))),
        )

        val currentCrash = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.CRASH, 4, 0),
            pid = 500,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 20_000L,
            summaryBytes = exactSummary,
            openTrace = null,
        )
        val currentNative = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0),
            pid = 500,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 20_000L,
            summaryBytes = null,
            openTrace = { ByteArrayInputStream(sig11Tombstone) },
        )
        val olderSameVersionNative = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0),
            pid = 400,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 10_000L,
            summaryBytes = oldSummary,
            openTrace = { ByteArrayInputStream(sig6Tombstone) },
        )

        val attributed = attributeExitCandidates(
            listOf(currentCrash, currentNative, olderSameVersionNative),
            expectedCoreCode = 40202,
            expectedBootId = 999L,
        )
        val ordered = selectNativeTraceCandidates(attributed)
        assertEquals(2, ordered.size)
        assertEquals(ExitMatch.CORRELATED, ordered[0].entry.match)
        assertTrue(ordered[0].correlatedToExact)
        assertEquals(ExitMatch.SAME_VERSION, ordered[1].entry.match)

        val done1 = CountDownLatch(1)
        val unsub1 = NativeCrashTraceCache.addListener { done1.countDown() }
        try {
            val key1 = NativeCrashTraceCache.computeCacheKey(attributed, expectedBootId = 999L)
            NativeCrashTraceCache.scheduleParseIfNeeded(attributed, expectedBootId = 999L)
            assertTrue(done1.await(3, TimeUnit.SECONDS))
            // Must select the current EXACT-correlated SIGSEGV (11), NOT the older SAME_VERSION SIGABRT (6).
            assertEquals(11, NativeCrashTraceCache.current(key1)?.signal)
            // Same PID + same timestamp normal CRASH must NOT inherit trace=true from CRASH_NATIVE.
            assertNull(NativeCrashTraceCache.observedTraceAvailability(attributed[0]))
            assertEquals(true, NativeCrashTraceCache.observedTraceAvailability(attributed[1]))

            // Values that previously collided under `timestampMs * 31 + pid`:
            // (ts=100, pid=32) -> 3132 vs (ts=101, pid=1) -> 3132.
            val colA = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0),
                pid = 32,
                uid = 1,
                processName = "io.bellbird.tts",
                timestampMs = 100L,
                summaryBytes = null,
                openTrace = { ByteArrayInputStream(sig6Tombstone) },
            )
            val colB = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 0),
                pid = 1,
                uid = 1,
                processName = "io.bellbird.tts",
                timestampMs = 101L,
                summaryBytes = null,
                openTrace = { ByteArrayInputStream(sig11Tombstone) },
            )
            val keyA = NativeCrashTraceCache.computeCacheKey(listOf(colA), expectedBootId = 1L)
            val keyB = NativeCrashTraceCache.computeCacheKey(listOf(colB), expectedBootId = 1L)
            assertNotEquals(keyA, keyB)
        } finally {
            unsub1()
            NativeCrashTraceCache.resetForTest()
        }
    }

    @Test fun tightenedNativeLibAllowlistsRejectPermissivePrefixes() {
        val frames = listOf(
            frameBytes(0x1111L, "/vendor/lib64/libQnnHtp_private.so", "0123456789abcdef"),
            frameBytes(0x2222L, "/vendor/lib64/libneuron_adapter_custom.so", "0123456789abcdef"),
            frameBytes(0x3333L, "/vendor/lib64/vulkan.unknown_vendor.so", "0123456789abcdef"),
            frameBytes(0x4444L, "/vendor/lib64/libQnnHtpV79Stub.so", "0123456789abcdef"),
            frameBytes(0x5555L, "/vendor/lib64/libneuronusdk_adapter.10.mtk.so", "0123456789abcdef"),
            frameBytes(0x6666L, "/vendor/lib64/libapusys_midware.so", "0123456789abcdef"),
            frameBytes(0x7777L, "/vendor/lib64/vulkan.adreno.so", "0123456789abcdef"),
        )
        val bytes = buildSyntheticTombstone(
            tid = 42L,
            signal = 11,
            siCode = 1,
            hasFaultAddr = true,
            faultAddr = 0x28L,
            abortMsg = null,
            threads = listOf(42L to frames),
        )
        val parsed = TombstoneParser.parse(ByteArrayInputStream(bytes), ExitMatch.EXACT)
        assertEquals(7, parsed.frames.size)
        for (i in 0..2) {
            assertEquals(NativeLib.VENDOR_OTHER, parsed.frames[i].lib)
            assertNull("frame $i must redact relPc", parsed.frames[i].relPc)
            assertNull("frame $i must redact buildId", parsed.frames[i].buildIdPrefix)
        }
        assertEquals(NativeLib.QNN_HTP, parsed.frames[3].lib)
        assertEquals(0x4444L, parsed.frames[3].relPc)
        assertEquals(NativeLib.MTK_NEURON, parsed.frames[4].lib)
        assertEquals(0x5555L, parsed.frames[4].relPc)
        assertEquals(NativeLib.MTK_APUSYS, parsed.frames[5].lib)
        assertEquals(0x6666L, parsed.frames[5].relPc)
        assertEquals(NativeLib.VULKAN_ICD, parsed.frames[6].lib)
        assertEquals(0x7777L, parsed.frames[6].relPc)

        // Direct classifyNativeLib spot-checks for valid vs spoofed names.
        assertEquals(NativeLib.QNN_HTP, classifyNativeLib("/vendor/lib64/libQnnHtp.so"))
        assertEquals(NativeLib.QNN_HTP, classifyNativeLib("/vendor/lib64/libQnnHtpPrepare.so"))
        assertEquals(NativeLib.QNN_HTP, classifyNativeLib("/vendor/lib64/libQnnHtpProfilingReader.so"))
        assertEquals(NativeLib.QNN_HTP, classifyNativeLib("/vendor/lib64/libQnnHtpV81.so"))
        assertEquals(NativeLib.QNN_HTP, classifyNativeLib("/vendor/lib64/libQnnHtpV79Skel.so"))
        assertEquals(NativeLib.VENDOR_OTHER, classifyNativeLib("/vendor/lib64/libQnnHtpExtra.so"))
        assertEquals(NativeLib.MTK_NEURON, classifyNativeLib("/vendor/lib64/libneuron_adapter_mgvi.so"))
        assertEquals(NativeLib.MTK_NEURON, classifyNativeLib("/vendor/lib64/libneuronusdk_adapter.mtk.so"))
        assertEquals(NativeLib.MTK_NEURON, classifyNativeLib("/vendor/lib64/libneuron_sys_util.so"))
        assertEquals(NativeLib.VENDOR_OTHER, classifyNativeLib("/vendor/lib64/libneuron_runtime_fake.so"))
        assertEquals(NativeLib.MTK_APUSYS, classifyNativeLib("/vendor/lib64/libapu_mdw.so"))
        assertEquals(NativeLib.VENDOR_OTHER, classifyNativeLib("/vendor/lib64/libapusys_fake.so"))
        assertEquals(NativeLib.VULKAN_ICD, classifyNativeLib("/vendor/lib64/vulkan.mali.so"))
        assertEquals(NativeLib.VULKAN_ICD, classifyNativeLib("/system/lib64/libvulkan.so"))
    }

    @Test fun getSubReasonReflectiveUsesCapitalRAndHandlesMissing() {
        class WithSubReason {
            @Suppress("unused")
            fun getSubReason(): Int = 19
        }
        class WithOldLowercaseOnly {
            @Suppress("unused")
            fun getSubreason(): Int = 99
        }
        assertEquals(19, readSubReasonReflective(WithSubReason()))
        assertNull(readSubReasonReflective(WithOldLowercaseOnly()))
        assertNull(readSubReasonReflective(Any()))
    }

    @Test fun crashLoopGuardRespectsSamePhaseCrashOnlyAndResetsOnUpgrade() {
        val dir = Files.createTempDirectory("bb-loop-test").toFile()
        try {
            val f = File(dir, "crash_loop.bin")
            // Seed current version cleanly (first install).
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.IDLE, Exit.UNKNOWN))
            // First native crash in OPEN_MING_DIT -> count=1 (not deferred yet).
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            // Different phase resets count to 1 instead of triggering deferral!
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_WAVE, Exit.CRASH_NATIVE))
            // Non-crash exits including SIGNALED(SIGKILL=9), SIGNALED(0), UNKNOWN, LMK, USER must NEVER defer.
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_WAVE, Exit.SIGNALED, 9))
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_WAVE, Exit.SIGNALED, 0))
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_WAVE, Exit.UNKNOWN, 0))
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_WAVE, Exit.LOW_MEMORY, 0))
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_WAVE, Exit.USER, 0))
            // Two consecutive SIGNALED(SIGSEGV=11) in the SAME phase -> CRASH_LOOP!
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.SIGNALED, 11))
            assertEquals(RecoveryState.CRASH_LOOP, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.SIGNALED, 11))
            CrashLoopGuard.clearForRetry(f, 40202)
            // Two consecutive CRASH_NATIVE in the SAME phase -> CRASH_LOOP!
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            assertEquals(RecoveryState.CRASH_LOOP, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            // Version upgrade MUST reset counter to 0 (even when new version crashes on launch 1).
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40203, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            // So a second crash on the new version only reaches count=1 (needs 2 consecutive on the new version).
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40203, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            assertEquals(RecoveryState.CRASH_LOOP, CrashLoopGuard.evaluatePrevious(f, 40203, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            // Retry clears deferred state.
            CrashLoopGuard.clearForRetry(f, 40203)
            assertFalse(CrashLoopGuard.isDeferred())
            // Codec round-trip.
            val rec = CrashLoopRecord(40203, 2, Phase.OPEN_MING_WAVE, true)
            assertEquals(rec, CrashLoopGuard.decode(CrashLoopGuard.encode(rec)))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun selfCheckUsesItsOwnModelFamilyEvenAfterModelSwitch() {
        val mingDone = StreamFacts(
            Route.SELF_CHECK, true, Outcome.DONE, 400, null, null,
            observation = null, modelFamily = ModelFamily.MING,
        )
        assertEquals(Verdict.INCOMPLETE, verdict(mingDone, ModelFamily.MING))
        assertEquals(
            Verdict.SYNTHESIS_FAILED,
            verdict(mingDone.copy(modelFamily = ModelFamily.VOXCPM2), ModelFamily.VOXCPM2),
        )
        // Switching active model to VOXCPM2 must NOT reclassify a stored MING self-check as SYNTHESIS_FAILED.
        val envSwitched = EnvironmentFacts(
            20, 35, 64, 4096, Target.V79, true, Exit.UNKNOWN, true, true, true,
            modelFamily = ModelFamily.VOXCPM2,
        )
        assertEquals(Verdict.INCOMPLETE, diagnosticSnapshot(envSwitched, EngineFacts(), emptyList(), check = mingDone).verdict)
    }

    @Test fun rotateBootIdPersistsHandlesCorruptionAndCorrelatesExitHistory() {
        val dir = Files.createTempDirectory("bb-bootid-test").toFile()
        try {
            val file = File(dir, BellbirdApplication.BOOT_ID_FILE_NAME)
            // First launch: file missing -> previous is 0L, persists launch1.
            assertEquals(0L, BellbirdApplication.rotateBootId(file, 0x1122334455667788L))
            assertEquals(8L, file.length())
            assertFalse(File(dir, "${file.name}.tmp").exists())

            // Second launch: returns launch1, persists launch2.
            val prevFromDisk = BellbirdApplication.rotateBootId(file, -0x0102030405060708L)
            assertEquals(0x1122334455667788L, prevFromDisk)
            assertEquals(8L, file.length())

            // Exact bootId round-trip into ExitHistory correlation.
            val exactSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = prevFromDisk)
            val otherSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 77L)
            val attributed = attributeExitCandidates(
                listOf(
                    RawExitCandidate(ExitHistoryEntry(Exit.CRASH, 4, 0), 100, 10001, "io.bellbird.tts", 50_000L, exactSummary, null),
                    RawExitCandidate(ExitHistoryEntry(Exit.CRASH, 4, 0), 101, 10001, "io.bellbird.tts", 49_000L, otherSummary, null),
                ),
                expectedCoreCode = 40202,
                expectedBootId = prevFromDisk,
            )
            assertEquals(ExitMatch.EXACT, attributed[0].entry.match)
            assertEquals(ExitMatch.SAME_VERSION, attributed[1].entry.match)

            // Third launch with negative bootId confirms signed 64-bit round-trip.
            assertEquals(-0x0102030405060708L, BellbirdApplication.rotateBootId(file, 42L))

            // Truncated/corrupt file returns 0L and recovers cleanly on write.
            file.writeBytes(byteArrayOf(1, 2, 3))
            assertEquals(0L, BellbirdApplication.rotateBootId(file, 99L))
            assertEquals(99L, BellbirdApplication.rotateBootId(file, 100L))

            // Oversized corrupt file returns 0L and recovers cleanly.
            file.writeBytes(ByteArray(16) { 0x7F })
            assertEquals(0L, BellbirdApplication.rotateBootId(file, 1234L))
            assertEquals(1234L, BellbirdApplication.rotateBootId(file, 5678L))

            // Directory path fails safely without throwing.
            assertEquals(0L, BellbirdApplication.rotateBootId(dir, 999L))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun rotateBootIdPreservesExistingFileOnTempWriteFailure() {
        val dir = Files.createTempDirectory("bb-bootid-fail-test").toFile()
        try {
            val file = File(dir, BellbirdApplication.BOOT_ID_FILE_NAME)
            assertEquals(0L, BellbirdApplication.rotateBootId(file, 0x0102030405060708L))
            val originalBytes = file.readBytes()

            // Force temp file creation to fail by placing a directory at `${file.name}.tmp`.
            val blockingTmp = File(dir, "${file.name}.tmp")
            assertTrue(blockingTmp.mkdir())
            assertEquals(0x0102030405060708L, BellbirdApplication.rotateBootId(file, 0x1111222233334444L))
            assertArrayEquals("existing bootId file must stay intact on failure", originalBytes, file.readBytes())
            assertTrue("must not delete pre-existing directory", blockingTmp.isDirectory)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun selectPreviousBootExitOnlyMatchesPreviousBootAndNeverMasksExactCrash() {
        val exactSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 999L)
        val otherBootSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 111L)

        val staleNativeFirst = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11),
            pid = 100,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 50_000L,
            summaryBytes = otherBootSummary,
            openTrace = null,
        )
        val staleAttributed = attributeExitCandidates(listOf(staleNativeFirst), 40202, expectedBootId = 999L)
        // Stale candidate from another launch must NOT be selected.
        assertNull(selectPreviousBootExit(staleAttributed, expectedBootId = 999L))
        // Missing previous bootId must NOT fall back to an unrelated launch.
        assertNull(selectPreviousBootExit(staleAttributed, expectedBootId = 0L))

        val otherLaunchUser = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.USER, 10, 0),
            pid = 200,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 60_000L,
            summaryBytes = otherBootSummary,
            openTrace = null,
        )
        val exactCrashSummary = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.OTHER, 13, 0),
            pid = 300,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 40_000L,
            summaryBytes = exactSummary,
            openTrace = null,
        )
        val correlatedNative = RawExitCandidate(
            entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11),
            pid = 300,
            uid = 10001,
            processName = "io.bellbird.tts",
            timestampMs = 40_000L,
            summaryBytes = null,
            openTrace = null,
        )
        val mixed = attributeExitCandidates(
            listOf(otherLaunchUser, exactCrashSummary, correlatedNative),
            expectedCoreCode = 40202,
            expectedBootId = 999L,
        )
        val selected = selectPreviousBootExit(mixed, expectedBootId = 999L)
        assertNotNull(selected)
        assertEquals(Exit.CRASH_NATIVE, selected!!.exit)
        assertEquals(11, selected.status)
    }

    @Test fun traceCacheEnforcesIndependentDeadlineOverBlockingReadAndReleasesInFlight() {
        NativeCrashTraceCache.resetForTest()
        val unblock = CountDownLatch(1)
        val closed = AtomicBoolean(false)
        val timedOutDone = CountDownLatch(1)
        val recoveryDone = CountDownLatch(1)
        var unsub: (() -> Unit)? = null
        try {
            val blockingStream = object : InputStream() {
                override fun read(): Int {
                    unblock.await(5, TimeUnit.SECONDS)
                    return -1
                }
                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    unblock.await(5, TimeUnit.SECONDS)
                    return -1
                }
                override fun close() {
                    closed.set(true)
                }
            }
            val hungCand = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11, match = ExitMatch.EXACT),
                pid = 900,
                uid = 10001,
                processName = "io.bellbird.tts",
                timestampMs = 90_000L,
                summaryBytes = null,
                openTrace = { blockingStream },
            )
            val hungKey = NativeCrashTraceCache.computeCacheKey(listOf(hungCand), expectedBootId = 55L)
            unsub = NativeCrashTraceCache.addListener { timedOutDone.countDown() }
            val startNanos = System.nanoTime()
            NativeCrashTraceCache.scheduleParseIfNeeded(
                listOf(hungCand),
                expectedBootId = 55L,
                totalBudgetMs = 80L,
            )
            assertTrue("deadline must publish TIMEOUT without waiting on blocked read()", timedOutDone.await(1, TimeUnit.SECONDS))
            val elapsedMs = (System.nanoTime() - startNanos) / 1_000_000L
            assertTrue("TIMEOUT took too long: ${elapsedMs}ms", elapsedMs < 900L)
            assertEquals(NativeTraceState.TIMEOUT, NativeCrashTraceCache.current(hungKey)?.state)
            unsub?.invoke()

            // Verify inFlight was released immediately and a healthy request still completes.
            val validTombstone = buildSyntheticTombstone(
                tid = 7L,
                signal = 11,
                siCode = 1,
                hasFaultAddr = true,
                faultAddr = 0x10L,
                abortMsg = null,
                threads = listOf(7L to listOf(frameBytes(0x100L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so"))),
            )
            val healthyCand = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11, match = ExitMatch.EXACT),
                pid = 901,
                uid = 10001,
                processName = "io.bellbird.tts",
                timestampMs = 91_000L,
                summaryBytes = null,
                openTrace = { ByteArrayInputStream(validTombstone) },
            )
            val healthyKey = NativeCrashTraceCache.computeCacheKey(listOf(healthyCand), expectedBootId = 56L)
            unsub = NativeCrashTraceCache.addListener { recoveryDone.countDown() }
            NativeCrashTraceCache.scheduleParseIfNeeded(listOf(healthyCand), expectedBootId = 56L, totalBudgetMs = 500L)
            assertTrue("subsequent parse must succeed after TIMEOUT", recoveryDone.await(2, TimeUnit.SECONDS))
            assertEquals(NativeTraceState.AVAILABLE, NativeCrashTraceCache.current(healthyKey)?.state)
        } finally {
            unsub?.invoke()
            unblock.countDown()
            NativeCrashTraceCache.resetForTest()
        }
        // Give the unblocked worker a moment to finish closing the timed-out stream.
        val deadline = System.currentTimeMillis() + 500L
        while (!closed.get() && System.currentTimeMillis() < deadline) {
            Thread.sleep(10L)
        }
        assertTrue("timed-out blocking stream must be closed once unblocked", closed.get())
    }

    @Test fun consumeDeferredForRetryIsAtomicAndSingleShot() {
        val dir = Files.createTempDirectory("bb-retry-test").toFile()
        try {
            val f = File(dir, "crash_loop.bin")
            CrashLoopGuard.evaluatePrevious(f, 40202, Phase.IDLE, Exit.UNKNOWN)
            CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_DIT, Exit.CRASH_NATIVE)
            assertEquals(RecoveryState.CRASH_LOOP, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_DIT, Exit.CRASH_NATIVE))
            assertTrue(CrashLoopGuard.consumeDeferredForRetry(f, 40202))
            assertFalse(CrashLoopGuard.consumeDeferredForRetry(f, 40202))
            assertFalse(CrashLoopGuard.isDeferred())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun traceCachePublishesTimeoutOverEarlierInvalidAndAllowsImmediateRescheduleInListener() {
        NativeCrashTraceCache.resetForTest()
        val unblock = CountDownLatch(1)
        val secondDone = CountDownLatch(1)
        var unsub: (() -> Unit)? = null
        try {
            val invalidCand = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11, match = ExitMatch.EXACT),
                pid = 910,
                uid = 10001,
                processName = "io.bellbird.tts",
                timestampMs = 92_000L,
                summaryBytes = null,
                openTrace = { ByteArrayInputStream(byteArrayOf(0xFF.toByte(), 0xFF.toByte())) },
            )
            val blockingStream = object : InputStream() {
                override fun read(): Int {
                    unblock.await(5, TimeUnit.SECONDS)
                    return -1
                }
                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    unblock.await(5, TimeUnit.SECONDS)
                    return -1
                }
            }
            val hungCand = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11, match = ExitMatch.SAME_VERSION),
                pid = 911,
                uid = 10001,
                processName = "io.bellbird.tts",
                timestampMs = 91_500L,
                summaryBytes = null,
                openTrace = { blockingStream },
            )
            val firstList = listOf(invalidCand, hungCand)
            val firstKey = NativeCrashTraceCache.computeCacheKey(firstList, expectedBootId = 70L)

            val validTombstone = buildSyntheticTombstone(
                tid = 9L,
                signal = 11,
                siCode = 1,
                hasFaultAddr = true,
                faultAddr = 0x20L,
                abortMsg = null,
                threads = listOf(9L to listOf(frameBytes(0x200L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so"))),
            )
            val followUpCand = RawExitCandidate(
                entry = ExitHistoryEntry(Exit.CRASH_NATIVE, 5, 11, match = ExitMatch.EXACT),
                pid = 912,
                uid = 10001,
                processName = "io.bellbird.tts",
                timestampMs = 93_000L,
                summaryBytes = null,
                openTrace = { ByteArrayInputStream(validTombstone) },
            )
            val followUpKey = NativeCrashTraceCache.computeCacheKey(listOf(followUpCand), expectedBootId = 71L)

            val rescheduled = AtomicBoolean(false)
            unsub = NativeCrashTraceCache.addListener {
                if (NativeCrashTraceCache.current(firstKey)?.state == NativeTraceState.TIMEOUT &&
                    rescheduled.compareAndSet(false, true)
                ) {
                    // Immediate reschedule inside listener MUST NOT be dropped by inFlight.
                    NativeCrashTraceCache.scheduleParseIfNeeded(
                        listOf(followUpCand),
                        expectedBootId = 71L,
                        totalBudgetMs = 500L,
                    )
                } else if (NativeCrashTraceCache.current(followUpKey)?.state == NativeTraceState.AVAILABLE) {
                    secondDone.countDown()
                }
            }
            NativeCrashTraceCache.scheduleParseIfNeeded(
                firstList,
                expectedBootId = 70L,
                totalBudgetMs = 80L,
            )
            assertTrue("immediate listener reschedule must complete after TIMEOUT", secondDone.await(2, TimeUnit.SECONDS))
            assertEquals(NativeTraceState.AVAILABLE, NativeCrashTraceCache.current(followUpKey)?.state)
        } finally {
            unsub?.invoke()
            unblock.countDown()
            NativeCrashTraceCache.resetForTest()
        }
    }

    @Test fun resolveNativeTraceStateChecksSdkBeforeCachedNoTrace() {
        assertEquals(NativeTraceState.UNSUPPORTED, resolveNativeTraceState(30, null))
        assertEquals(
            NativeTraceState.UNSUPPORTED,
            resolveNativeTraceState(30, NativeCrashSummary(NativeTraceState.NO_TRACE)),
        )
        assertEquals(
            NativeTraceState.UNSUPPORTED,
            resolveNativeTraceState(30, NativeCrashSummary(NativeTraceState.AVAILABLE)),
        )
        assertEquals(NativeTraceState.NO_TRACE, resolveNativeTraceState(31, null))
        assertEquals(
            NativeTraceState.AVAILABLE,
            resolveNativeTraceState(31, NativeCrashSummary(NativeTraceState.AVAILABLE)),
        )
    }
}
