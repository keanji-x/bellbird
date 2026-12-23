package io.bellbird.tts

import io.bellbird.tts.diagnostics.AbortHint
import io.bellbird.tts.diagnostics.AgeBucket
import io.bellbird.tts.diagnostics.CrashLoopGuard
import io.bellbird.tts.diagnostics.CrashLoopRecord
import io.bellbird.tts.diagnostics.DiagBackend
import io.bellbird.tts.diagnostics.DiagSubgraph
import io.bellbird.tts.diagnostics.DispatchPresence
import io.bellbird.tts.diagnostics.Exit
import io.bellbird.tts.diagnostics.ExitHistoryEntry
import io.bellbird.tts.diagnostics.ExitMatch
import io.bellbird.tts.diagnostics.FaultAddrClass
import io.bellbird.tts.diagnostics.ModelFamily
import io.bellbird.tts.diagnostics.NativeLib
import io.bellbird.tts.diagnostics.NativeTraceState
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.Phase
import io.bellbird.tts.diagnostics.PluginStep
import io.bellbird.tts.diagnostics.RawExitCandidate
import io.bellbird.tts.diagnostics.RecoveryState
import io.bellbird.tts.diagnostics.Route
import io.bellbird.tts.diagnostics.StreamFacts
import io.bellbird.tts.diagnostics.TombstoneParser
import io.bellbird.tts.diagnostics.Verdict
import io.bellbird.tts.diagnostics.attributeExitCandidates
import io.bellbird.tts.diagnostics.decodeFlightRecorder
import io.bellbird.tts.diagnostics.readSubReasonReflective
import io.bellbird.tts.diagnostics.selectNativeTraceCandidates
import io.bellbird.tts.diagnostics.verdict
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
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
        siCode: Int,
        hasFaultAddr: Boolean,
        faultAddr: Long,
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
        // Encode signed int32 as two's-complement uint64 varint (standard protobuf int32 wire).
        writeVarintField(sig, 3, siCode.toLong())
        writeVarintField(sig, 8, if (hasFaultAddr) 1L else 0L)
        if (hasFaultAddr) writeVarintField(sig, 9, faultAddr)
        writeBytesField(root, 10, sig.toByteArray())
        if (abortMsg != null) writeStringField(root, 14, abortMsg)
        // Unknown field 99 length-delimited (simulating memory_mappings) must be safely skipped.
        writeStringField(root, 99, "/secret/user/path/mapping")
        if (!threadsBeforeTid) {
            for ((k, fs) in threads) writeBytesField(root, 16, threadEntry(k, fs))
        }
        return root.toByteArray()
    }

    @Test fun tombstoneParserMatchesTidOutOfOrderAndEnforcesDoublePrivacy() {
        val otherThreadFrames = listOf(frameBytes(0x9999L, "/system/lib64/libc.so", "aaaaaaaaaaaaaaaa"))
        val crashFrames = mutableListOf(
            frameBytes(0x1234L, "/vendor/lib64/libLiteRtCompilerPlugin_MediaTek.so", "0123456789abcdefdeadbeef"),
            frameBytes(0x5555L, "[anon:libc_malloc]", "ffffffffffffffff"),
            frameBytes(0x2345L, "/data/app/~~abc/io.bellbird.tts/lib/arm64/libvoice_plugin_litert.so", "abcdef0123456789"),
        )
        repeat(15) { i -> crashFrames.add(frameBytes(0x3000L + i, "/system/lib64/libart.so")) }

        val bytes = buildSyntheticTombstone(
            tid = 777L,
            signal = 11, // SIGSEGV
            siCode = -6, // signed negative int32 (SI_TKILL)
            hasFaultAddr = true,
            faultAddr = 0x28L, // NEAR_NULL
            abortMsg = "INeuronService denied secret=/data/user/0/foo",
            threads = listOf(111L to otherThreadFrames, 777L to crashFrames),
            threadsBeforeTid = true,
        )

        val parsed = TombstoneParser.parse(ByteArrayInputStream(bytes), ExitMatch.CORRELATED)
        assertEquals(NativeTraceState.AVAILABLE, parsed.state)
        assertEquals(ExitMatch.CORRELATED, parsed.match)
        assertEquals(11, parsed.signal)
        assertEquals(-6, parsed.sigCode)
        assertEquals(FaultAddrClass.NEAR_NULL, parsed.faultAddrClass)
        assertEquals(0x28, parsed.faultOffset)
        assertEquals(AbortHint.NEURON_SERVICE, parsed.abortHint)
        assertEquals(12, parsed.frames.size)
        assertEquals(NativeLib.LITERT_MTK_COMPILER, parsed.frames[0].lib)
        assertEquals(0x1234L, parsed.frames[0].relPc)
        assertEquals(0x0123456789abcdefL, parsed.frames[0].buildIdPrefix)
        // Double privacy guard: UNKNOWN/anon frame MUST wipe relPc and buildIdPrefix.
        assertEquals(NativeLib.UNKNOWN, parsed.frames[1].lib)
        assertNull(parsed.frames[1].relPc)
        assertNull(parsed.frames[1].buildIdPrefix)
        assertEquals(NativeLib.PLUGIN_LITERT, parsed.frames[2].lib)
    }

    @Test fun tombstoneParserDropsHighFaultAddressesAndHandlesGzipAndInvalid() {
        val highAddr = buildSyntheticTombstone(
            tid = 10L,
            signal = 11,
            siCode = 1,
            hasFaultAddr = true,
            faultAddr = 0x00007f1234567890L,
            abortMsg = null,
            threads = emptyList(),
        )
        val highParsed = TombstoneParser.parse(ByteArrayInputStream(highAddr))
        assertEquals(FaultAddrClass.OTHER, highParsed.faultAddrClass)
        assertNull(highParsed.faultOffset)

        val noAddr = buildSyntheticTombstone(
            tid = 10L,
            signal = 6,
            siCode = -6,
            hasFaultAddr = false,
            faultAddr = 0x28L,
            abortMsg = null,
            threads = emptyList(),
        )
        val noAddrParsed = TombstoneParser.parse(ByteArrayInputStream(noAddr))
        assertEquals(FaultAddrClass.ABSENT, noAddrParsed.faultAddrClass)
        assertNull(noAddrParsed.faultOffset)

        // Gzip header must be rejected as INVALID (raw protobuf expected).
        val gzipLike = byteArrayOf(0x1F, 0x8B.toByte(), 0x08, 0x00, 0x00)
        assertEquals(NativeTraceState.INVALID, TombstoneParser.parse(ByteArrayInputStream(gzipLike)).state)

        // Empty stream -> NO_TRACE.
        assertEquals(NativeTraceState.NO_TRACE, TombstoneParser.parse(ByteArrayInputStream(ByteArray(0))).state)

        // Truncated stream with partial valid signal -> TRUNCATED.
        val truncated = TombstoneParser.parse(
            ByteArrayInputStream(highAddr),
            maxBytes = highAddr.size - 1,
        )
        assertEquals(NativeTraceState.TRUNCATED, truncated.state)
    }

    @Test fun threeTierExitAttributionAndCandidatePriority() {
        val exactSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40202, bootId = 99L)
        val oldSummary = BellbirdApplication.encodeProcessStateSummary(coreCode = 40201, bootId = 88L)
        fun cand(
            exit: Exit,
            pid: Int,
            uid: Int,
            proc: String,
            ts: Long,
            summary: ByteArray?,
            trace: Boolean = false,
        ) = RawExitCandidate(
            entry = ExitHistoryEntry(exit, exit.ordinal, 0, ageBucket = AgeBucket.LT_1M, traceAvailable = trace),
            pid = pid,
            uid = uid,
            processName = proc,
            timestampMs = ts,
            summaryBytes = summary,
            openTrace = null,
        )

        val attributed = attributeExitCandidates(
            listOf(
                cand(Exit.CRASH, 100, 10001, "io.bellbird.tts", 50_000L, exactSummary),
                cand(Exit.CRASH_NATIVE, 100, 10001, "io.bellbird.tts", 49_000L, null, trace = true),
                cand(Exit.CRASH_NATIVE, 200, 10001, "io.bellbird.tts", 49_000L, null, trace = true),
                cand(Exit.CRASH_NATIVE, 300, 10001, "io.bellbird.tts", 10_000L, oldSummary, trace = true),
            ),
            expectedCoreCode = 40202,
        )
        assertEquals(ExitMatch.EXACT, attributed[0].entry.match)
        assertEquals(ExitMatch.CORRELATED, attributed[1].entry.match)
        assertEquals(ExitMatch.UNATTRIBUTED, attributed[2].entry.match)
        assertEquals(ExitMatch.UNATTRIBUTED, attributed[3].entry.match)

        val top2 = selectNativeTraceCandidates(attributed, limit = 2)
        assertEquals(2, top2.size)
        assertEquals(ExitMatch.CORRELATED, top2[0].entry.match)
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

    @Test fun crashLoopGuardDefersAfterThresholdAndResetsOnRetryOrUpgrade() {
        val dir = Files.createTempDirectory("bb-loop-test").toFile()
        try {
            val f = File(dir, "crash_loop.bin")
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            assertEquals(RecoveryState.CRASH_LOOP, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            // Retry clears deferred state.
            CrashLoopGuard.clearForRetry(f, 40202)
            assertFalse(CrashLoopGuard.isDeferred())
            // User stop never triggers crash loop.
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.USER))
            // Upgrade resets counter.
            CrashLoopGuard.evaluatePrevious(f, 40202, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE)
            assertEquals(RecoveryState.NONE, CrashLoopGuard.evaluatePrevious(f, 40203, Phase.OPEN_MING_DIT, Exit.CRASH_NATIVE))
            // Codec round-trip.
            val rec = CrashLoopRecord(40203, 2, Phase.OPEN_MING_WAVE, true)
            assertEquals(rec, CrashLoopGuard.decode(CrashLoopGuard.encode(rec)))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun mingDoneWithoutObservationReturnsIncompleteNotSynthesisFailed() {
        val mingDone = StreamFacts(Route.SELF_CHECK, true, Outcome.DONE, 400, null, null, observation = null)
        assertEquals(Verdict.INCOMPLETE, verdict(mingDone, ModelFamily.MING))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(mingDone, ModelFamily.VOXCPM2))
    }

    @Test fun flightRecorderWireDecodesSubgraphStepAndDelegation() {
        val packedEv = 2L or (10L shl 8) or (9L shl 16) or (((2L) or (1L shl 2)) shl 24) or (77L shl 32)
        val meta = 1L or (64L shl 8) or (3L shl 16) or (20L shl 24)
        val wire = longArrayOf(
            1L, // version
            9L * 256L + 12L, // legacy word: OPEN_MING_DIT count=9
            0x1122L, // boot_id
            packedEv, // active
            packedEv, // last_fail
            -4L, // accel_status
            16L, // vendor_status
            120L, // delegated
            128L, // total
            0x07L, // probe_attempted
            0x05L, // probe_success
            meta, // meta word
        )
        val snap = decodeFlightRecorder(wire)!!
        assertEquals(Phase.OPEN_MING_DIT, snap.legacyPhase)
        assertEquals(9L, snap.legacyCount)
        assertEquals(DiagBackend.LITERT, snap.active!!.backend)
        assertEquals(DiagSubgraph.MING_DIT, snap.active!!.subgraph)
        assertEquals(PluginStep.COMPILE, snap.active!!.step)
        assertEquals(DispatchPresence.PRESENT, snap.active!!.dispatchPresent)
        assertEquals(1, snap.active!!.selectedAdapter)
        assertEquals(77L, snap.active!!.seq)
        assertEquals(3, snap.graphsOpened)
        assertEquals(20, snap.graphsExpected)
        assertEquals(120, snap.delegatedNodes)
        assertEquals(128, snap.totalNodes)
    }
}
