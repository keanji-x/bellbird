package io.bellbird.tts

import io.bellbird.tts.channels.DiagnosticsChannelHandler
import io.bellbird.tts.channels.ExportCoordinator
import io.bellbird.tts.channels.ExportPhase
import io.bellbird.tts.channels.PendingExport
import io.bellbird.tts.channels.encodeExportReportUtf8
import io.bellbird.tts.diagnostics.SelfCheckGate
import io.bellbird.tts.diagnostics.Backend
import io.bellbird.tts.diagnostics.Breadcrumb
import io.bellbird.tts.diagnostics.CrashKind
import io.bellbird.tts.diagnostics.CrashSite
import io.bellbird.tts.diagnostics.CrashThread
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.EngineFacts
import io.bellbird.tts.diagnostics.EnvironmentFacts
import io.bellbird.tts.diagnostics.Exit
import io.bellbird.tts.diagnostics.ExitHint
import io.bellbird.tts.diagnostics.ExitHistoryEntry
import io.bellbird.tts.diagnostics.ModelFamily
import io.bellbird.tts.diagnostics.InitState
import io.bellbird.tts.diagnostics.InitStep
import io.bellbird.tts.diagnostics.JvmCrashBreadcrumb
import io.bellbird.tts.diagnostics.JvmCrashRecord
import io.bellbird.tts.diagnostics.NativeCrashSummary
import io.bellbird.tts.diagnostics.NativeFrameSummary
import io.bellbird.tts.diagnostics.Observation
import io.bellbird.tts.diagnostics.Operator
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.PackState
import io.bellbird.tts.diagnostics.PcmHealth
import io.bellbird.tts.diagnostics.PcmMeter
import io.bellbird.tts.diagnostics.Phase
import io.bellbird.tts.diagnostics.Quarter
import io.bellbird.tts.diagnostics.RecentStreams
import io.bellbird.tts.diagnostics.Route
import io.bellbird.tts.diagnostics.SocMatch
import io.bellbird.tts.diagnostics.SocVendor
import io.bellbird.tts.diagnostics.Stage
import io.bellbird.tts.diagnostics.StreamFacts
import io.bellbird.tts.diagnostics.StreamLmBackend
import io.bellbird.tts.diagnostics.Target
import io.bellbird.tts.diagnostics.Verdict
import io.bellbird.tts.diagnostics.appendObservation
import io.bellbird.tts.diagnostics.classifyMusicOpenOutcome
import io.bellbird.tts.diagnostics.classifyMusicReadOutcome
import io.bellbird.tts.diagnostics.selfCheckProtocol
import io.bellbird.tts.diagnostics.classifyCrashKind
import io.bellbird.tts.diagnostics.classifyCrashSite
import io.bellbird.tts.diagnostics.classifyCrashThread
import io.bellbird.tts.diagnostics.classifyExitHint
import io.bellbird.tts.diagnostics.decodeObservation
import io.bellbird.tts.diagnostics.diagnosticSnapshot
import io.bellbird.tts.diagnostics.previousBreadcrumb
import io.bellbird.tts.diagnostics.resolveDiagnosticSocIndex
import io.bellbird.tts.diagnostics.verdict
import java.io.File
import java.io.IOException
import io.bellbird.tts.engine.ModelSourceTier
import io.bellbird.tts.packaging.SOC_REGISTRY_SEEDS
import io.bellbird.tts.packaging.resolveDeviceModelGuideInfo
import io.bellbird.tts.speech.SafeCancelToken
import io.bellbird.tts.speech.useStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin
import org.junit.Assert.*
import org.junit.Test

class DiagnosticsTest {
    private fun pcm(count: Int, sample: (Int) -> Int): ByteArray {
        val bytes = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
        repeat(count) { bytes.putShort(sample(it).toShort()) }
        return bytes.array()
    }

    private fun measure(bytes: ByteArray, chunk: Int = bytes.size): PcmHealth {
        val meter = PcmMeter(24_000)
        for (offset in bytes.indices step chunk) {
            val part = bytes.copyOfRange(offset, minOf(bytes.size, offset + chunk))
            meter.add(part, part.size)
        }
        return meter.finish()!!
    }

    @Test fun quietAlternatingTailAndSpeechBandToneHaveDistinctRatiosAtSameRms() {
        val body = pcm(24000) { (16384 * sin(2 * PI * it / 24)).roundToInt() }
        val buzz = pcm(2880) { if (it % 2 == 0) 256 else -256 }
        val tone = pcm(2880) { (362 * sin(2 * PI * it / 24)).roundToInt() }
        val noisy = measure(body + buzz, 482)
        assertEquals(measure(body + buzz), noisy)
        assertEquals(-9.031, noisy.bodyDb!!, 0.001)
        assertEquals(-42.144, noisy.tailDb, 0.001)
        assertEquals(2879.0 / 2880, noisy.tailHfRatio!!, 0.000001)
        assertEquals(0L, noisy.hardJumpCount)
        val clean = measure(body + tone)
        assertEquals(noisy.tailDb, clean.tailDb, 0.02)
        assertEquals(0.017, clean.tailHfRatio!!, 0.001)
        assertEquals(16384, clean.peakAbs)
        assertEquals(0L, clean.clipCount)
    }

    @Test fun positiveAndNegativeRailsAndCrossPacketStepsUseWideArithmetic() {
        val values = intArrayOf(0, 16383, -1, -32768, 32767, 32767)
        val stats = measure(pcm(values.size) { values[it] }, 2)
        assertEquals(32768, stats.peakAbs)
        assertEquals(3L, stats.clipCount)
        assertEquals(3L, stats.hardJumpCount)
        assertNull(stats.bodyDb)
        assertTrue(stats.tailHfRatio!! in 0.0..1.0)
    }

    @Test fun shortSilentAndPartialBinsHaveExplicitMissingValues() {
        assertNull(PcmMeter(24_000).finish())
        val meter = PcmMeter(24_000)
        meter.add(byteArrayOf(1, 0, 127, 127), 2)
        val single = meter.finish()!!
        assertEquals(1, single.peakAbs)
        assertNull(single.tailHfRatio)
        assertNull(single.bodyDb)
        val silent = measure(ByteArray(5760))
        assertEquals(-120.0, silent.tailDb, 0.0)
        assertNull(silent.tailHfRatio)
        val quiet = measure(pcm(240) { 32767 } + pcm(2641) { 1 })
        assertEquals(0.0, quiet.bodyDb!!, 0.001)
        assertEquals(-90.309, quiet.tailDb, 0.001)
        assertEquals(0.0, quiet.tailHfRatio!!, 0.0)
        assertEquals(1L, quiet.hardJumpCount)
    }

    @Test fun aidlAttemptsFinishOnceEvenWithoutAStreamHandle() {
        val history = RecentStreams()
        for (token in listOf(0L, 1L, 2L)) {
            val guard = SafeCancelToken(cancelFn = {}, freeFn = {})
            if (token == 2L) guard.cancel()
            val measurement = history.begin(Route.AIDL_SINGLE, 24_000)
            guard.useStream(
                token, open = { 0L }, free = { error("no stream to free") },
                onFinish = { measurement.finish(guard.isCancelled()) },
            ) { Unit }
        }
        val entries = history.snapshot()
        assertEquals(listOf(Outcome.CANCELLED, Outcome.OPEN_FAILED, Outcome.OPEN_FAILED), entries.map { it.outcome })
        assertEquals(listOf(false, false, true), entries.map { it.first })
    }

    @Test fun historyHasFixedCapacityDetachedSnapshotsAndNoSystemTrackCounter() {
        val history = RecentStreams()
        assertTrue(history.snapshot().isEmpty())
        history.begin(Route.SYSTEM, 24_000).finish(true, 77)
        val before = history.snapshot()
        assertNull(before.single().underruns)
        assertTrue(before.single().first)
        assertEquals(Outcome.CANCELLED, before.single().outcome)
        repeat(4) { history.begin(Route.PREVIEW, 24_000).finish(false, it) }
        assertEquals(listOf(3, 2, 1), history.snapshot().map { it.underruns })
        assertTrue(history.snapshot().none { it.first })
        assertEquals(1, before.size)
    }

    @Test fun concurrentWritersAndReadersCannotObserveTornStreams() {
        val history = RecentStreams()
        val start = CountDownLatch(1)
        val pool = Executors.newFixedThreadPool(8)
        try {
            val jobs = (1..8).map { id ->
                pool.submit {
                    start.await()
                    val bytes = pcm(16) { id }
                    repeat(500) {
                        val stream = history.begin(Route.PREVIEW, 24_000)
                        stream.add(bytes, bytes.size)
                        stream.finish(false, id)
                        val snapshot = history.snapshot()
                        assertTrue(snapshot.size in 1..3)
                        snapshot.forEach { assertEquals(it.underruns, it.health!!.peakAbs) }
                    }
                }
            }
            start.countDown()
            jobs.forEach { it.get(10, TimeUnit.SECONDS) }
        } finally {
            pool.shutdownNow()
        }
        assertEquals(3, history.snapshot().size)
    }

    private val env = EnvironmentFacts(20, 35, 64, 16384, Target.V75, true, Exit.UNKNOWN, true, true, true)

    @Test fun maliciousTextAndPathsCannotBecomeReportFields() {
        val attacks = listOf(
            "第七章 私密书籍正文", "试听内容: PersonalPreview", "低沉柔和，模仿某人",
            "custom_alices_secret_voice", "/storage/emulated/0/MyBook/Reader.wav",
            "C:\\Users\\Private\\Audio.mp3", "content://private/recordings/77",
            "qnn:v75\n```\n[leak](https://invalid.example)", "ASCIIOnlySecret",
            "user@example.org", "00:11:22:33:44:55", "10.20.30.40", "abc\u0000xyz",
        )
        val baseline = diagnosticSnapshot(env.copy(target = Target.UNKNOWN), EngineFacts(), emptyList())
        assertNull(baseline.verdict)
        for (attack in attacks) {
            // Feed hostile values through both raw hardware fallback and tag projection.
            val guide = resolveDeviceModelGuideInfo(attack, attack, attack)
            for (raw in listOf(guide.displaySocCode, guide.targetTag, attack)) {
                val snapshot = diagnosticSnapshot(env.copy(target = Target.fromTag(raw)), EngineFacts(), emptyList())
                assertEquals(baseline, snapshot)
                assertFalse(snapshot.report.contains(attack))
            }
        }
        assertEquals(Target.V75, Target.fromTag("qnn:v75"))
        assertEquals(Target.V85, Target.fromTag("qnn:v85"))
        assertEquals(Target.UNKNOWN, Target.fromTag("qnn:v75 "))
        assertEquals(Target.LITERT_NPU, Target.fromTag("litert:npu"))
        assertEquals(Target.LITERT_GPU, Target.fromTag("litert:gpu"))
        assertEquals(Target.UNKNOWN, Target.fromTag("litert:npu "))
        assertEquals(Target.UNKNOWN, Target.fromTag("litert:cpu"))
    }

    @Test fun snapshotTypesCannotHoldFreeTextBuffersOrExceptions() {
        val facts = listOf(
            EngineFacts::class.java,
            EnvironmentFacts::class.java,
            StreamFacts::class.java,
            PcmHealth::class.java,
            Observation::class.java,
            Operator::class.java,
            Quarter::class.java,
            Breadcrumb::class.java,
            JvmCrashRecord::class.java,
            ExitHistoryEntry::class.java,
            NativeCrashSummary::class.java,
            NativeFrameSummary::class.java,
        )
        val scalars = setOf(Int::class.javaObjectType, Long::class.javaObjectType, Boolean::class.javaObjectType, Double::class.javaObjectType)
        for (type in facts) for (field in type.declaredFields) {
            val t = field.type
            val closedList = t == List::class.java && (field.genericType as java.lang.reflect.ParameterizedType)
                .actualTypeArguments.single() in listOf(
                    Quarter::class.java,
                    Operator::class.java,
                    ExitHistoryEntry::class.java,
                    NativeFrameSummary::class.java,
                )
            assertTrue("${type.simpleName}.${field.name}:${t.simpleName}", t.isPrimitive || t.isEnum || t in scalars || t in facts || closedList)
        }
    }

    @Test fun invalidPackResultSurvivesSuccessfulLocalFallback() {
        val facts = EngineFacts(pack = PackState.VERIFIED, anchorBefore = false)
            .preparing(ModelSourceTier.PRIVATE_FILES_DIR, 12L, isPack = true)
            .progress(InitState.INVALID_MODEL)
            .preparing(ModelSourceTier.PRIVATE_FILES_DIR, null)
            .progress(InitState.READY)
        assertEquals(InitState.READY, facts.init)
        assertEquals(InitState.INVALID_MODEL, facts.packInit)
        assertEquals(12L, facts.packCode)
        assertEquals(false, facts.anchorBefore)
        val retry = facts.preparing(ModelSourceTier.PRIVATE_FILES_DIR, 13L, isPack = true).progress(InitState.READY)
        assertEquals(13L, retry.packCode)
        assertEquals(InitState.READY, retry.packInit)
    }

    @Test fun renderedReportIsStableAndKeepsMissingSeparateFromZero() {
        val facts = EngineFacts(
            InitState.READY, PackState.VERIFIED, false, 1, ModelSourceTier.PRIVATE_FILES_DIR,
            true, Stage.VERIFIED, true, anchorBefore = false, packInit = InitState.READY,
            litertPlugin = false,
        )
        val stream = StreamFacts(
            Route.PREVIEW, true, Outcome.DONE, 420, 0,
            PcmHealth(16384, 0, 0, -9.031, -42.144, 2879.0 / 2880, listOf(
                Quarter(6000, -9.031, 0.017, 0), Quarter(6000, -9.031, 0.017, 0),
                Quarter(6000, -9.031, 0.017, 0), Quarter(6000, -11.9, 0.018, 0),
            )), audioMs = 1120.0,
        )
        val standard = standardStream().let { it.copy(observation = it.observation!!.copy(
            setupMs = 3.0, firstPatchMs = 231.5, firstEmitMs = 254.0, anchorFailed = false,
        )) }
        val snapshot = diagnosticSnapshot(env, facts, listOf(stream), Breadcrumb(Phase.IDLE, 320), standard.observation, standard)
        val report = snapshot.report
        assertEquals(Verdict.HEALTHY, snapshot.verdict)
        assertEquals(
            mapOf(
                "report" to report,
                "verdict" to "HEALTHY",
                "initState" to "READY",
                "traceState" to "NO_TRACE",
            ),
            snapshot.toMap(),
        )
        val golden = javaClass.getResourceAsStream("/diagnostics-v2.md")!!.bufferedReader().use { it.readText() }
        assertEquals(golden.trimEnd(), report)
        assertTrue(report.startsWith("## Bellbird diagnostics v2\n```text\n"))
        assertTrue(report.contains("underruns=0\npeak_abs=16384"))
        assertTrue(report.contains("body_rms_dbfs=-9.0\ntail_rms_dbfs=-42.1\ntail_hf_ratio=1.000"))
        val missing = diagnosticSnapshot(env.copy(htpActive = null), EngineFacts(), listOf(
            stream.copy(route = Route.SYSTEM, health = null, underruns = null, outcome = Outcome.REJECTED),
        )).report
        assertTrue(missing.contains("htp_active=unknown"))
        assertTrue(missing.contains("litert_plugin=unknown"))
        assertTrue(missing.contains("underruns=unknown\npeak_abs=unknown"))
    }
    private fun wire(extra: Boolean = false): DoubleArray {
        val rows = if (extra) 6 else 5
        val width = if (extra) 11 else 10
        val a = DoubleArray(26 + rows * width)
        doubleArrayOf(2.0, 26.0, width.toDouble(), rows.toDouble(),
            1.0, 210.0, 180.0, 540.0, 340.0, 40.0, 1.0, 0.0, 2.8, 1.2, 0.0,
            1.0, 32.0, -21.2, 0.0, 1.0, 0.0, 100.0, 0.0, 0.0, 1024.0, 122.0,
        ).copyInto(a)
        repeat(rows) { i ->
            doubleArrayOf((i + 1).toDouble(), 1.0, 2.0, if (i == 4) 42.0 else 48.0,
                if (i == 3) 400.0 else 41.0, 1.2 + i, 0.3 + i / 10.0, 0.0, 0.9, 0.0,
            ).copyInto(a, 26 + width * i)
        }
        return a
    }

    private fun standardStream(): StreamFacts {
        val q = listOf(-18.0, -20.0, -24.0, -48.0).map { Quarter(6000, it, 0.08, 0) }
        return StreamFacts(Route.SELF_CHECK, true, Outcome.DONE, 310, null,
            PcmHealth(20152, 0, 0, -19.0, -48.0, 0.08, q), decodeObservation(wire()), 3200.0)
    }

    @Test fun wireHandlesExtensionsAndRejectsHostileNumbers() {
        val next = decodeObservation(wire(true))!!
        assertEquals("op_6", next.ops.last().label)
        assertEquals(decodeObservation(wire())!!.ops, next.ops.take(5))
        assertNull(decodeObservation(wire().dropLast(1).toDoubleArray()))
        for ((i, value) in listOf(0 to 3.0, 1 to 2.0, 2 to -1.0, 3 to 1e100,
            26 to 1.5, 36 to 1.0, 28 to 1000.0, 27 to Double.NaN, 4 to Double.POSITIVE_INFINITY)) {
            assertNull(decodeObservation(wire().also { it[i] = value }))
        }
        assertEquals(Backend.UNKNOWN, decodeObservation(wire().also { it[27] = 99.0 })!!.ops.first().backend)
    }

    @Test fun verdictIsDeterministicAndNeverPassesMissingEvidence() {
        val s = standardStream()
        val o = s.observation!!
        assertEquals(Verdict.HEALTHY, verdict(s))
        assertEquals(Verdict.INCOMPLETE, verdict(s.copy(observation = o.copy(ops = o.ops.drop(1)))))
        assertEquals(Verdict.ENGINE_NOT_READY, verdict(s.copy(observation = null, outcome = Outcome.OPEN_FAILED)))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(s.copy(observation = null, outcome = Outcome.REJECTED)))
        assertEquals(Verdict.SLOW_OR_FALLBACK, verdict(s.copy(firstPcmMs = 4151)))
        assertEquals(Verdict.ANCHOR_CONTAMINATED, verdict(s.copy(observation = o.copy(anchorHealthy = false))))
        assertEquals(Verdict.SUBGRAPH_ANOMALY, verdict(s.copy(outcome = Outcome.READ_FAILED,
            observation = o.copy(ops = listOf(o.ops.first().copy(bad = 1))))))
    }

    @Test fun exactRollingQuartersAreIndependentOfReadSizeAndExposeEarlierBuzz() {
        val signal = pcm(24000 + 120) {
            when ((it - 120) / 6000) {
                0 -> 4096
                1 -> 2048
                2 -> if (it % 2 == 0) 256 else -256
                else -> 0
            }
        }
        val q = measure(signal, 478).quarters
        assertEquals(q, measure(signal).quarters)
        assertEquals(4, q.size)
        assertTrue(q.all { it!!.samples == 6000 })
        assertEquals(-18.06, q[0]!!.db, 0.01)
        assertEquals(-24.08, q[1]!!.db, 0.01)
        assertTrue(q[2]!!.hf!! > 0.99)
        assertNull(q[3]!!.hf)
        val partial = measure(pcm(24007) { if (it == 24006) 32767 else 0 }).quarters
        assertEquals(6007, partial[3]!!.samples)
        assertEquals(1, partial[3]!!.jumps)
        val short = measure(pcm(6024) { 1 }).quarters
        assertEquals(listOf(null, null, 24, 6000), short.map { it?.samples })
    }

    @Test fun sparseIntraBlockSpikesReachBothTheStructuredVerdictAndSharedReport() {
        for (spikes in listOf(0, 7)) {
            val signal = pcm(76800) { i ->
                if (i in 1..(2400 * spikes) && i % 2400 == 0) 26000
                else (4000 * sin(PI * i / 24)).toInt()
            }
            val health = measure(signal)
            assertEquals(2L * spikes, health.hardJumpCount)
            assertEquals(0L, health.clipCount)
            val check = standardStream().copy(health = health)
            val snapshot = diagnosticSnapshot(env, EngineFacts(), emptyList(), check = check)
            val expected = if (spikes == 0) Verdict.HEALTHY else Verdict.PCM_ANOMALY
            assertEquals(expected, snapshot.verdict)
            assertTrue(snapshot.report.contains("verdict=$expected"))
            assertTrue(snapshot.report.contains("boundary_jumps=0 intra_jumps=${2 * spikes}"))
        }
    }

    @Test fun seamCountsExcludeReadSplitsAndSumToHardJumps() {
        val h = measure(pcm(6) { if (it in 2..3) -32768 else 32767 }, 2)
        val s = standardStream()
        val seam = s.copy(health = h, observation = s.observation!!.copy(boundary = 1))
        assertEquals(2, h.quarters.last()!!.jumps)
        assertTrue(buildString { appendObservation(seam) }.contains("boundary_jumps=1 intra_jumps=1"))
        assertEquals(Verdict.STREAM_BOUNDARY_ARTIFACT, verdict(seam))
    }

    @Test fun stageCodesAreClosedAndCountersArePreserved() {
        assertEquals(Breadcrumb(Phase.OPEN_ENC, 57), previousBreadcrumb(57L * 256 + 6))
        assertEquals(Breadcrumb(Phase.IDLE, 0), previousBreadcrumb(0))
        assertEquals(12, Phase.OPEN_MING_DIT.ordinal)
        assertEquals(13, Phase.OPEN_MING_WAVE.ordinal)
        assertEquals(14, Phase.OPEN_MING_PREFILL.ordinal)
        assertEquals(15, Phase.OPEN_MING_DECODE.ordinal)
        assertEquals(Breadcrumb(Phase.OPEN_MING_DIT, 9), previousBreadcrumb(9L * 256 + 12))
        assertEquals(Breadcrumb(Phase.OPEN_MING_WAVE, 10), previousBreadcrumb(10L * 256 + 13))
        assertEquals(Breadcrumb(Phase.OPEN_MING_PREFILL, 11), previousBreadcrumb(11L * 256 + 14))
        assertEquals(Breadcrumb(Phase.OPEN_MING_DECODE, 12), previousBreadcrumb(12L * 256 + 15))
        assertNull(previousBreadcrumb(255))
        assertNull(previousBreadcrumb(-1))
    }

    @Test fun exitHintClassifiesWhitelistPatternsWithoutLeakingText() {
        assertEquals(ExitHint.NONE, classifyExitHint(null))
        assertEquals(ExitHint.NONE, classifyExitHint("   "))
        assertEquals(
            ExitHint.FGS_NOT_IN_TIME,
            classifyExitHint("Context.startForegroundService() did not then call Service.startForeground() / ForegroundServiceDidNotStartInTimeException"),
        )
        assertEquals(
            ExitHint.FGS_NOT_ALLOWED,
            classifyExitHint("ForegroundServiceStartNotAllowedException: secret /data/user/0/foo"),
        )
        assertEquals(
            ExitHint.FGS_TIMEOUT,
            classifyExitHint("dataSync timeout after 6h"),
        )
        assertEquals(ExitHint.MEMORY_LIMITER, classifyExitHint("MemoryLimiter:AnonSwap kill"))
        assertEquals(ExitHint.OOM, classifyExitHint("java.lang.OutOfMemoryError: Failed to allocate"))
        assertEquals(ExitHint.OOM, classifyExitHint("killed by oom"))
        assertEquals(ExitHint.OTHER, classifyExitHint("room bloom doom cleanup"))
        assertEquals(ExitHint.SECURITY, classifyExitHint("SecurityException: private"))
        assertEquals(ExitHint.ILLEGAL_STATE, classifyExitHint("IllegalStateException"))
        assertEquals(ExitHint.CLASS_CAST, classifyExitHint("ClassCastException"))
        assertEquals(ExitHint.UNSATISFIED_LINK, classifyExitHint("UnsatisfiedLinkError"))
        assertEquals(ExitHint.TRANSACTION_TOO_LARGE, classifyExitHint("TransactionTooLargeException"))
        assertEquals(ExitHint.OTHER, classifyExitHint("some arbitrary secret description"))

        val rendered = diagnosticSnapshot(
            env.copy(
                previousExit = Exit.OTHER,
                previousExitCode = 17,
                previousSubreason = 3,
                previousPssMb = 512L,
                previousRssMb = 1024L,
                previousExitHint = ExitHint.MEMORY_LIMITER,
                previousJvmCrash = CrashKind.OOM,
                previousJvmThread = CrashThread.WORKER,
                previousJvmSite = CrashSite.ENGINE_BRIDGE,
            ),
            EngineFacts(
                init = InitState.OPEN_FAILED,
                initStep = InitStep.OPEN_NATIVE,
                initError = CrashKind.UNSATISFIED_LINK,
            ),
            emptyList(),
        ).report
        assertTrue(rendered.contains("previous_exit_code=17\n"))
        assertTrue(rendered.contains("previous_subreason=3\n"))
        assertTrue(rendered.contains("previous_pss_mb=512\n"))
        assertTrue(rendered.contains("previous_rss_mb=1024\n"))
        assertTrue(rendered.contains("previous_exit_hint=MEMORY_LIMITER\n"))
        assertTrue(rendered.contains("previous_jvm_crash=OOM\n"))
        assertTrue(rendered.contains("previous_jvm_thread=WORKER\n"))
        assertTrue(rendered.contains("previous_jvm_site=ENGINE_BRIDGE\n"))
        assertTrue(rendered.contains("init_step=OPEN_NATIVE\n"))
        assertTrue(rendered.contains("init_error=UNSATISFIED_LINK\n"))
    }

    @Test fun jvmCrashBreadcrumbRoundTripsConsumesOnceAndChainsHandler() {
        assertEquals(CrashKind.NONE, classifyCrashKind(null))
        assertEquals(CrashKind.OOM, classifyCrashKind(OutOfMemoryError("secret")))
        assertEquals(CrashKind.UNSATISFIED_LINK, classifyCrashKind(UnsatisfiedLinkError("lib.so")))
        assertEquals(CrashKind.INIT_ERROR, classifyCrashKind(NoClassDefFoundError("Foo")))
        assertEquals(CrashKind.SECURITY, classifyCrashKind(SecurityException("denied")))
        assertEquals(CrashKind.ILLEGAL_STATE, classifyCrashKind(IllegalStateException("bad")))
        assertEquals(CrashKind.CLASS_CAST, classifyCrashKind(ClassCastException("cast")))
        assertEquals(CrashKind.NPE, classifyCrashKind(NullPointerException("null")))
        assertEquals(CrashKind.IO, classifyCrashKind(IOException("disk")))
        assertEquals(CrashKind.OTHER, classifyCrashKind(IllegalArgumentException("arg")))

        assertEquals(CrashThread.UNKNOWN, classifyCrashThread(null))
        assertEquals(CrashThread.MAIN, classifyCrashThread("main"))
        assertEquals(CrashThread.WORKER, classifyCrashThread("BellbirdWorker-3"))
        assertEquals(CrashThread.ASYNC_INIT, classifyCrashThread("BellbirdAsyncInit"))
        assertEquals(CrashThread.PREVIEW, classifyCrashThread("BellbirdPreviewPlayer"))
        assertEquals(CrashThread.MUSIC, classifyCrashThread("BellbirdMusicLoop"))
        assertEquals(CrashThread.TTS_BINDER, classifyCrashThread("Binder:1234_5"))
        assertEquals(CrashThread.AIDL, classifyCrashThread("BellbirdAidlEngine"))
        assertEquals(CrashThread.OTHER, classifyCrashThread("secret-user-thread"))

        val appErr = IllegalStateException("private /data/book.txt")
        appErr.stackTrace = arrayOf(
            StackTraceElement("android.os.Looper", "loop", "Looper.java", 1),
            StackTraceElement("io.bellbird.tts.channels.ModelsChannelHandler", "handle", "ModelsChannelHandler.kt", 633),
        )
        assertEquals(CrashSite.MODELS_CH, classifyCrashSite(appErr.stackTrace))
        assertEquals(
            CrashSite.FRAMEWORK,
            classifyCrashSite(arrayOf(StackTraceElement("android.app.ActivityThread", "main", "AT.java", 1))),
        )
        assertEquals(CrashSite.UNKNOWN, classifyCrashSite(emptyArray()))

        assertNull(JvmCrashBreadcrumb.decode(null))
        assertNull(JvmCrashBreadcrumb.decode(byteArrayOf(2, 1, 1)))
        assertNull(JvmCrashBreadcrumb.decode(ByteArray(16) { 99 }))
        assertNull(JvmCrashBreadcrumb.decode(ByteArray(16).also { it[0] = 2; it[1] = 120 }))
        assertNull(JvmCrashBreadcrumb.decode(ByteArray(16).also { it[0] = 2 }))

        val tmpDir = java.nio.file.Files.createTempDirectory("bb-crash-test").toFile()
        try {
            JvmCrashBreadcrumb.resetForTest()
            val file = File(tmpDir, "jvm_crash.code")
            var chainedThread: Thread? = null
            var chainedThrowable: Throwable? = null
            val handler = JvmCrashBreadcrumb.createHandler(
                fileProvider = { file },
                previous = { t, e ->
                    chainedThread = t
                    chainedThrowable = e
                },
            )
            val fakeThread = Thread("BellbirdWorker-7")
            handler.uncaughtException(fakeThread, appErr)
            assertSame(fakeThread, chainedThread)
            assertSame(appErr, chainedThrowable)
            assertEquals(16L, file.length())

            // First-exception-wins: second crash must NOT overwrite the first record.
            handler.uncaughtException(Thread("main"), OutOfMemoryError("secondary"))

            // Delayed consumption: loadPrevious does NOT delete file.
            val loaded = JvmCrashBreadcrumb.loadPrevious(file, currentBootId = 0L)
            assertEquals(
                JvmCrashRecord(CrashKind.ILLEGAL_STATE, CrashThread.WORKER, CrashSite.MODELS_CH),
                loaded,
            )
            assertTrue(file.exists())

            // Confirm healthy clears persisted record.
            JvmCrashBreadcrumb.confirmHealthyAndClear(file, currentBootId = 0L)
            assertFalse(file.exists())
            assertNull(JvmCrashBreadcrumb.loadPrevious(file, currentBootId = 0L))

            // Unwritable file path must never block chaining to the previous handler.
            JvmCrashBreadcrumb.resetForTest()
            chainedThrowable = null
            val brokenHandler = JvmCrashBreadcrumb.createHandler(
                fileProvider = { tmpDir },
                previous = { _, e -> chainedThrowable = e },
            )
            brokenHandler.uncaughtException(fakeThread, appErr)
            assertSame(appErr, chainedThrowable)
        } finally {
            JvmCrashBreadcrumb.resetForTest()
            tmpDir.deleteRecursively()
        }
    }

    @Test fun recordInitThrowableTransitionsLoadingToOpenFailed() {
        val original = Diagnostics.engine
        try {
            Diagnostics.updateEngine {
                EngineFacts(
                    init = InitState.LOADING,
                    packInit = InitState.LOADING,
                    initStep = InitStep.OPEN_NATIVE,
                )
            }
            Diagnostics.recordInitThrowable(IllegalStateException("secret"))
            assertEquals(InitState.OPEN_FAILED, Diagnostics.engine.init)
            assertEquals(InitState.OPEN_FAILED, Diagnostics.engine.packInit)
            assertEquals(InitStep.OPEN_NATIVE, Diagnostics.engine.initStep)
            assertEquals(CrashKind.ILLEGAL_STATE, Diagnostics.engine.initError)
        } finally {
            Diagnostics.updateEngine { original }
        }
    }

    @Test fun fgsSubclassesAndTimeoutsClassifyBeforeBroaderParents() {
        class ForegroundServiceStartNotAllowedException : IllegalStateException("blocked")
        class CannotPostForegroundServiceNotificationException : RuntimeException("no channel")
        class RemoteServiceException : RuntimeException("remote")

        assertEquals(CrashKind.FGS, classifyCrashKind(ForegroundServiceStartNotAllowedException()))
        assertEquals(CrashKind.FGS, classifyCrashKind(CannotPostForegroundServiceNotificationException()))
        assertEquals(CrashKind.FGS, classifyCrashKind(RemoteServiceException()))
        assertEquals(CrashKind.ILLEGAL_STATE, classifyCrashKind(IllegalStateException("other")))

        assertEquals(ExitHint.FGS_TIMEOUT, classifyExitHint("ForegroundServiceTimeout reached"))
        assertEquals(ExitHint.FGS_TIMEOUT, classifyExitHint("ForegroundServiceDidNotStopInTimeException: dataSync"))
        assertEquals(ExitHint.FGS_TIMEOUT, classifyExitHint("fgs_timeout exceeded"))
        assertEquals(ExitHint.FGS_TIMEOUT, classifyExitHint("A foreground service of type dataSync did not stop within its timeout"))
        assertEquals(ExitHint.FGS_TIMEOUT, classifyExitHint("time limit exceeded for fgs"))
        assertEquals(ExitHint.FGS_NOT_IN_TIME, classifyExitHint("Context.startForegroundService() did not then call Service.startForeground()"))
    }

    @Test fun jvmCrashHandlerRetriesInstallAfterFailureAndChainsInFinally() {
        val tmpDir = java.nio.file.Files.createTempDirectory("bb-install-test").toFile()
        try {
            JvmCrashBreadcrumb.resetForTest()
            val file = File(tmpDir, "jvm_crash.code")
            var attempts = 0
            var installedHandler: Thread.UncaughtExceptionHandler? = null
            try {
                JvmCrashBreadcrumb.installHandler(
                    file = file,
                    getPrevious = { null },
                    setDefault = {
                        attempts += 1
                        throw SecurityException("denied")
                    },
                )
                fail("expected SecurityException")
            } catch (_: SecurityException) {
                // expected
            }
            assertEquals(1, attempts)

            // Must allow retry after failed setDefaultUncaughtExceptionHandler.
            JvmCrashBreadcrumb.installHandler(
                file = file,
                getPrevious = { null },
                setDefault = {
                    attempts += 1
                    installedHandler = it
                },
            )
            assertEquals(2, attempts)
            assertNotNull(installedHandler)

            // Once installed, subsequent calls are idempotent.
            JvmCrashBreadcrumb.installHandler(
                file = file,
                getPrevious = { null },
                setDefault = {
                    attempts += 1
                    fail("should not reinstall after success")
                },
            )
            assertEquals(2, attempts)

            // Even if fileProvider throws inside handler, previous is still invoked.
            var chained = false
            val brokenProvider = JvmCrashBreadcrumb.createHandler(
                fileProvider = { throw OutOfMemoryError("provider boom") },
                previous = { _, _ -> chained = true },
            )
            brokenProvider.uncaughtException(Thread("main"), RuntimeException("orig"))
            assertTrue(chained)
        } finally {
            JvmCrashBreadcrumb.resetForTest()
            tmpDir.deleteRecursively()
        }
    }

    @Test fun updateEngineSerializesConcurrentTransitionsWithoutLostUpdates() {
        val original = Diagnostics.engine
        val pool = Executors.newFixedThreadPool(8)
        val start = CountDownLatch(1)
        try {
            Diagnostics.updateEngine { EngineFacts(packCode = 0L) }
            val jobs = (1..8).map {
                pool.submit {
                    start.await()
                    repeat(500) {
                        Diagnostics.updateEngine { cur -> cur.copy(packCode = (cur.packCode ?: 0L) + 1L) }
                    }
                }
            }
            start.countDown()
            jobs.forEach { it.get(10, TimeUnit.SECONDS) }
            assertEquals(4_000L, Diagnostics.engine.packCode)
        } finally {
            pool.shutdownNow()
            Diagnostics.updateEngine { original }
        }
    }

    @Test fun engineBridgeSafeQueriesDoNotThrowWhenNativeLibraryUnavailableOnJvm() {
        assertFalse(EngineBridge.nativeLoaded)
        assertFalse(EngineBridge.isHtpActiveSafe())
        assertFalse(EngineBridge.supportsBatch4Safe())
        assertNull(EngineBridge.observationSafe(0L))
        assertEquals("[]", EngineBridge.listBuiltinStylePresetsJson())
    }

    @Test fun exportReportValidationEnforcesTypeNonEmptyAndUtf8Limit() {
        val max = DiagnosticsChannelHandler.MAX_EXPORT_REPORT_BYTES
        assertNull(encodeExportReportUtf8(null))
        assertNull(encodeExportReportUtf8(42))
        assertNull(encodeExportReportUtf8(""))
        assertNull(encodeExportReportUtf8("a".repeat(max + 1)))
        assertNull(encodeExportReportUtf8("中".repeat(max / 3 + 1)))
        assertArrayEquals("ok\n报告".toByteArray(Charsets.UTF_8), encodeExportReportUtf8("ok\n报告"))
        assertEquals(max, encodeExportReportUtf8("a".repeat(max))!!.size)
        assertEquals(max / 3 * 3, encodeExportReportUtf8("中".repeat(max / 3))!!.size)
    }

    @Test fun exportCoordinatorEnforcesMutexAndSingleReleaseAcrossPickerWriteAndDestroy() {
        assertFalse(DiagnosticsChannelHandler.isExportRequestCode(4199))
        assertTrue(DiagnosticsChannelHandler.isExportRequestCode(4200))
        assertTrue(DiagnosticsChannelHandler.isExportRequestCode(4263))
        assertFalse(DiagnosticsChannelHandler.isExportRequestCode(4264))
        val owner = Any()
        val replies = mutableListOf<Any?>()
        val result = object : io.flutter.plugin.common.MethodChannel.Result {
            override fun success(r: Any?) { replies.add(r) }
            override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) = Unit
            override fun notImplemented() = Unit
        }
        val coord = ExportCoordinator<PendingExport>()
        val gate = SelfCheckGate()

        // 1. WAV writing blocks TXT; duplicate/late callbacks are ignored; finishing reopens.
        val id1 = gate.begin()!!
        gate.complete(true)
        assertTrue(gate.beginExport(id1))
        val wavSlot = coord.tryBegin(owner, true, PendingExport(PendingReply(result, null)))!!
        assertNull(coord.tryBegin(owner, false, PendingExport(PendingReply(result, null), byteArrayOf(1))))
        val wavWriting = coord.transitionToWriting(wavSlot)!!
        assertEquals(ExportPhase.WRITING, wavWriting.phase)
        assertNull(coord.tryBegin(owner, false, PendingExport(PendingReply(result, null), byteArrayOf(2))))
        assertNull(coord.awaitingFor(owner, wavSlot.requestCode))
        assertFalse(coord.cancelAwaitingPicker(wavSlot))
        assertNull(coord.transitionToWriting(wavSlot))
        // onDestroy during WRITING must not release slot or gate early.
        assertNull(coord.destroyAwaitingPicker(owner))
        assertTrue(wavWriting.payload.pending.complete(null))
        assertNull(gate.begin()) // gate still held by worker
        assertTrue(coord.finishWriting(wavWriting))
        assertFalse(coord.finishWriting(wavWriting))
        gate.endExport()
        assertFalse(wavWriting.payload.pending.complete(true)) // reply delivered once (null)
        assertEquals(listOf<Any?>(null), replies)

        // 2. TXT writing blocks both WAV and TXT until finished.
        val txtSlot = coord.tryBegin(owner, false, PendingExport(PendingReply(result, null), byteArrayOf(3, 4)))!!
        val txtWriting = coord.transitionToWriting(txtSlot)!!
        assertNull(coord.tryBegin(owner, true, PendingExport(PendingReply(result, null))))
        assertNull(coord.tryBegin(owner, false, PendingExport(PendingReply(result, null), byteArrayOf(5))))
        assertNull(coord.destroyAwaitingPicker(owner))
        assertArrayEquals(byteArrayOf(3, 4), txtWriting.payload.reportBytes)
        assertTrue(coord.finishWriting(txtWriting))
        assertNull(coord.current())

        // 3. onDestroy during AWAITING_PICKER clears slot and releases SelfCheckGate exactly once.
        assertTrue(gate.beginExport(id1))
        val awaiting = coord.tryBegin(owner, true, PendingExport(PendingReply(result, null)))!!
        val cleared = coord.destroyAwaitingPicker(owner)
        assertSame(awaiting, cleared)
        assertTrue(cleared!!.isSelfCheckWav)
        gate.endExport()
        assertNull(coord.awaitingFor(owner, awaiting.requestCode))
        assertNotNull(gate.begin()) // gate is now free
    }

    @Test fun exportCoordinatorIsolatesOwnersWithSameRequestCode() {
        val ownerA = Any()
        val ownerB = Any()
        val replies = mutableListOf<Any?>()
        val result = object : io.flutter.plugin.common.MethodChannel.Result {
            override fun success(r: Any?) { replies.add(r) }
            override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) = Unit
            override fun notImplemented() = Unit
        }
        val coord = ExportCoordinator<PendingExport>()
        val gate = SelfCheckGate()
        val id = gate.begin()!!
        gate.complete(true)
        assertTrue(gate.beginExport(id))

        val slotA = coord.tryBegin(ownerA, true, PendingExport(PendingReply(result, null)))!!
        assertNull(coord.destroyAwaitingPicker(ownerB))
        assertNull(coord.awaitingFor(ownerB, slotA.requestCode))
        assertSame(slotA, coord.current())
        assertNull(gate.begin())
        val matched = coord.awaitingFor(ownerA, slotA.requestCode)!!
        val writing = coord.transitionToWriting(matched)!!
        assertTrue(coord.finishWriting(writing))
        gate.endExport()
        assertTrue(writing.payload.pending.complete(true))
        assertNotNull(gate.begin())
        assertEquals(listOf<Any?>(true), replies)

        val txtA = coord.tryBegin(ownerA, false, PendingExport(PendingReply(result, null), byteArrayOf(7)))!!
        assertNull(coord.destroyAwaitingPicker(ownerB))
        assertNull(coord.awaitingFor(ownerB, txtA.requestCode))
        assertSame(txtA, coord.awaitingFor(ownerA, txtA.requestCode))
        assertTrue(coord.cancelAwaitingPicker(txtA))
    }

    @Test fun exportCoordinatorRejectsStaleRequestCodeFromPreviousRound() {
        val owner = Any()
        val noOp = object : io.flutter.plugin.common.MethodChannel.Result {
            override fun success(r: Any?) = Unit
            override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) = Unit
            override fun notImplemented() = Unit
        }
        val coord = ExportCoordinator<PendingExport>()
        val round1 = coord.tryBegin(owner, false, PendingExport(PendingReply(noOp, null), byteArrayOf(1)))!!
        val req1 = round1.requestCode
        assertTrue(coord.cancelAwaitingPicker(round1))

        val round2 = coord.tryBegin(owner, false, PendingExport(PendingReply(noOp, null), byteArrayOf(2)))!!
        val req2 = round2.requestCode
        assertNotEquals(req1, req2)
        assertTrue(DiagnosticsChannelHandler.isExportRequestCode(req1))
        assertTrue(DiagnosticsChannelHandler.isExportRequestCode(req2))
        assertNull(coord.awaitingFor(owner, req1))
        assertFalse(coord.cancelAwaitingPicker(round1))
        assertNull(coord.transitionToWriting(round1))
        assertSame(round2, coord.current())
        val writing2 = coord.transitionToWriting(coord.awaitingFor(owner, req2)!!)!!
        assertTrue(coord.finishWriting(writing2))
        assertNull(coord.current())
    }

    @Test fun stereoMeterIgnoresInterChannelOffsetAndComputesFrameDuration() {
        val frames = 48_000
        val buf = ByteBuffer.allocate(frames * 4).order(ByteOrder.LITTLE_ENDIAN)
        repeat(frames) {
            buf.putShort(20_000)
            buf.putShort(-20_000)
        }
        val stereo = buf.array()
        val history = RecentStreams()
        val m = history.begin(Route.SELF_CHECK, 48_000, ModelFamily.MUSIC, channels = 2)
        m.outcome = Outcome.DONE
        m.add(stereo, stereo.size)
        val facts = m.finish(false)
        assertEquals(1000.0, facts.audioMs, 1e-6)
        assertEquals(20_000, facts.health!!.peakAbs)
        assertEquals(0L, facts.health.hardJumpCount)
        assertEquals(0L, facts.health.clipCount)

        // Single-channel jump on Left (20000 -> -20000) is detected; Right stays steady.
        val jump = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(20_000).putShort(-20_000)
            .putShort(-20_000).putShort(-20_000).array()
        val jumpMeter = PcmMeter(48_000, channels = 2)
        jumpMeter.add(jump, jump.size)
        assertEquals(1L, jumpMeter.finish()!!.hardJumpCount)
    }

    @Test fun musicVerdictCoversHealthRtfAndFailures() {
        val healthy = PcmHealth(20_000, 0, 0, -10.0, -12.0, 0.1)
        val base = StreamFacts(
            Route.SELF_CHECK, true, Outcome.DONE, 250, null, healthy,
            observation = null, audioMs = 10_000.0, elapsedMs = 4_000.0, modelFamily = ModelFamily.MUSIC,
        )
        assertEquals(Verdict.HEALTHY, verdict(base, ModelFamily.MUSIC))
        assertEquals(Verdict.HEALTHY, verdict(base.copy(health = healthy.copy(clipCount = 1)), ModelFamily.MUSIC))
        assertEquals(Verdict.SLOW_OR_FALLBACK, verdict(base.copy(elapsedMs = 10_500.0), ModelFamily.MUSIC))
        assertEquals(Verdict.PCM_ANOMALY, verdict(base.copy(health = healthy.copy(peakAbs = 0)), ModelFamily.MUSIC))
        assertEquals(Verdict.PCM_ANOMALY, verdict(base.copy(health = healthy.copy(hardJumpCount = 1)), ModelFamily.MUSIC))
        assertEquals(Verdict.INCOMPLETE, verdict(base.copy(health = null), ModelFamily.MUSIC))
        assertEquals(Verdict.ENGINE_NOT_READY, verdict(base.copy(outcome = classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_NOT_INIT)), ModelFamily.MUSIC))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(base.copy(outcome = classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_CANCELLED)), ModelFamily.MUSIC))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(base.copy(outcome = classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_INTERNAL)), ModelFamily.MUSIC))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(base.copy(outcome = classifyMusicReadOutcome(EngineBridge.STATUS_ERR_CANCELLED)), ModelFamily.MUSIC))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(base.copy(outcome = classifyMusicReadOutcome(EngineBridge.STATUS_ERR_INTERNAL)), ModelFamily.MUSIC))
        val rendered = buildString { appendObservation(base) }
        assertTrue(rendered.contains("total_ms=4000.00 audio_ms=10000.00 rtf=0.400"))

        val musicSnap = diagnosticSnapshot(env.copy(modelFamily = ModelFamily.VOXCPM2), EngineFacts(), emptyList(), check = base)
        assertEquals(Verdict.HEALTHY, musicSnap.verdict)
        assertTrue(musicSnap.report.contains("protocol=2 outcome=DONE verdict=HEALTHY"))
        assertEquals(1, selfCheckProtocol(ModelFamily.VOXCPM2))
        assertEquals(2, selfCheckProtocol(ModelFamily.MUSIC))

        // Generation mismatch during music open stays MUSIC + protocol=2 + ENGINE_NOT_READY after switch.
        val mismatch = base.copy(outcome = classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_NOT_INIT))
        val mismatchSnap = diagnosticSnapshot(env.copy(modelFamily = ModelFamily.VOXCPM2), EngineFacts(), emptyList(), check = mismatch)
        assertEquals(Verdict.ENGINE_NOT_READY, mismatchSnap.verdict)
        assertTrue(mismatchSnap.report.contains("protocol=2 outcome=OPEN_FAILED verdict=ENGINE_NOT_READY"))

        // UNKNOWN self-check never inherits env.modelFamily on re-render.
        for (check in listOf(
            base.copy(outcome = Outcome.OPEN_FAILED, modelFamily = ModelFamily.UNKNOWN),
            base.copy(outcome = Outcome.DONE, observation = null, modelFamily = ModelFamily.UNKNOWN),
        )) {
            val underMusic = diagnosticSnapshot(env.copy(modelFamily = ModelFamily.MUSIC), EngineFacts(), emptyList(), check = check)
            val underVox = diagnosticSnapshot(env.copy(modelFamily = ModelFamily.VOXCPM2), EngineFacts(), emptyList(), check = check)
            assertEquals(underMusic.verdict, underVox.verdict)
            assertTrue(underMusic.report.contains("protocol=1 outcome=${check.outcome} verdict=${underMusic.verdict}"))
            assertTrue(underVox.report.contains("protocol=1 outcome=${check.outcome} verdict=${underVox.verdict}"))
        }
    }

    private fun wireWithHeader(headerLen: Int, streamLmBackend: Double = 0.0, fallback: Double = 0.0): DoubleArray {
        val rows = 5
        val width = 10
        val base = wire()
        val a = DoubleArray(headerLen + rows * width)
        base.copyInto(a, destinationOffset = 0, startIndex = 0, endIndex = 26)
        a[1] = headerLen.toDouble()
        for (i in 26 until headerLen) a[i] = 0.0
        if (headerLen > 34) a[34] = streamLmBackend
        if (headerLen > 35) a[35] = fallback
        base.copyInto(a, destinationOffset = headerLen, startIndex = 26, endIndex = 26 + rows * width)
        return a
    }

    @Test fun wireDecodesStreamLmBackendAndFallbackSlotsAndHandlesLegacyHeaders() {
        val legacy34 = decodeObservation(wireWithHeader(34))!!
        assertEquals(StreamLmBackend.UNKNOWN, legacy34.streamLmBackend)
        assertNull(legacy34.streamFallbackTriggered)

        val partial35 = decodeObservation(wireWithHeader(35, streamLmBackend = 1.0))!!
        assertEquals(StreamLmBackend.ACCEL, partial35.streamLmBackend)
        assertNull(partial35.streamFallbackTriggered)

        val accel = decodeObservation(wireWithHeader(36, streamLmBackend = 1.0, fallback = 0.0))!!
        assertEquals(StreamLmBackend.ACCEL, accel.streamLmBackend)
        assertEquals(false, accel.streamFallbackTriggered)

        val cpuFallback = decodeObservation(wireWithHeader(36, streamLmBackend = 2.0, fallback = 1.0))!!
        assertEquals(StreamLmBackend.CPU, cpuFallback.streamLmBackend)
        assertEquals(true, cpuFallback.streamFallbackTriggered)

        val unknownBackend = decodeObservation(wireWithHeader(36, streamLmBackend = 99.0, fallback = 0.0))!!
        assertEquals(StreamLmBackend.UNKNOWN, unknownBackend.streamLmBackend)
        assertEquals(false, unknownBackend.streamFallbackTriggered)

        // Invalid flag domain for slot [35] must fail decoding closed.
        assertNull(decodeObservation(wireWithHeader(36, streamLmBackend = 1.0, fallback = 2.0)))
    }

    @Test fun mingVerdictRequiresAccelLmWithoutFallbackWhileStayingFailClosed() {
        val vox = standardStream()
        val voxObs = vox.observation!!
        val mingOps = (1..5).map { id -> Operator(id, Backend.MISSING, 0, 0, 0L, null, null, 0L, null, false) }
        val mingObs = voxObs.copy(
            ops = mingOps,
            anchorHealthy = null,
            anchorFailed = false,
            eos = true,
            limit = false,
            patches = 54L,
            totalMs = 3100.0,
            streamLmBackend = StreamLmBackend.ACCEL,
            streamFallbackTriggered = false,
        )
        val mingCheck = vox.copy(
            observation = mingObs,
            audioMs = 4186.92,
            firstPcmMs = 1500,
            modelFamily = ModelFamily.MING,
        )

        // Healthy Ming self-check (including exact thresholds) and snapshot using check.modelFamily.
        assertEquals(Verdict.HEALTHY, verdict(mingCheck, ModelFamily.MING))
        assertEquals(
            Verdict.HEALTHY,
            verdict(mingCheck.copy(firstPcmMs = 2000, observation = mingObs.copy(totalMs = 4186.92)), ModelFamily.MING),
        )
        val healthySnap = diagnosticSnapshot(env.copy(modelFamily = ModelFamily.VOXCPM2), EngineFacts(), emptyList(), check = mingCheck)
        assertEquals(Verdict.HEALTHY, healthySnap.verdict)
        assertTrue(healthySnap.report.contains("outcome=DONE verdict=HEALTHY"))

        // Fast CPU / fault-fallback Ming MUST report SLOW_OR_FALLBACK even when RTF <= 1.0 and TTFA <= 2000.
        for ((backend, fallback) in listOf(
            StreamLmBackend.CPU to true,
            StreamLmBackend.ACCEL to true,
            StreamLmBackend.CPU to false,
        )) {
            assertEquals(
                "backend=$backend fallback=$fallback",
                Verdict.SLOW_OR_FALLBACK,
                verdict(
                    mingCheck.copy(
                        observation = mingObs.copy(
                            streamLmBackend = backend,
                            streamFallbackTriggered = fallback,
                        ),
                    ),
                    ModelFamily.MING,
                ),
            )
        }

        // Slow Ming self-check reports SLOW_OR_FALLBACK, not INCOMPLETE.
        val slowCheck = mingCheck.copy(observation = mingObs.copy(totalMs = 4754.66))
        assertEquals(Verdict.SLOW_OR_FALLBACK, verdict(slowCheck, ModelFamily.MING))
        assertEquals(Verdict.SLOW_OR_FALLBACK, verdict(mingCheck.copy(firstPcmMs = 2001), ModelFamily.MING))
        val slowSnap = diagnosticSnapshot(env.copy(modelFamily = ModelFamily.VOXCPM2), EngineFacts(), emptyList(), check = slowCheck)
        assertEquals(Verdict.SLOW_OR_FALLBACK, slowSnap.verdict)
        assertTrue(slowSnap.report.contains("outcome=DONE verdict=SLOW_OR_FALLBACK"))

        // Missing backend/fallback evidence (including legacy 34-field and partial 35-field wires) fails closed as INCOMPLETE.
        assertEquals(
            Verdict.INCOMPLETE,
            verdict(mingCheck.copy(observation = mingObs.copy(streamLmBackend = StreamLmBackend.UNKNOWN)), ModelFamily.MING),
        )
        assertEquals(
            Verdict.INCOMPLETE,
            verdict(mingCheck.copy(observation = mingObs.copy(streamFallbackTriggered = null)), ModelFamily.MING),
        )
        val legacyWireObs = decodeObservation(wireWithHeader(34))!!.copy(
            ops = mingOps,
            anchorHealthy = null,
            eos = true,
            limit = false,
            patches = 54L,
            totalMs = 3100.0,
        )
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = legacyWireObs), ModelFamily.MING))
        val partial35Obs = decodeObservation(wireWithHeader(35, streamLmBackend = 1.0))!!.copy(
            ops = mingOps,
            anchorHealthy = null,
            eos = true,
            limit = false,
            patches = 54L,
            totalMs = 3100.0,
        )
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = partial35Obs), ModelFamily.MING))

        // Missing firstPcmMs or non-positive/non-finite audioMs fails closed to INCOMPLETE (never coerced to 0).
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(firstPcmMs = null), ModelFamily.MING))
        for (badAudioMs in listOf(0.0, -1.0, Double.NaN, Double.POSITIVE_INFINITY)) {
            assertEquals(
                "audioMs=$badAudioMs",
                Verdict.INCOMPLETE,
                verdict(mingCheck.copy(audioMs = badAudioMs), ModelFamily.MING),
            )
        }

        // Full fail-closed Ming anomaly & incomplete matrix.
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = null), ModelFamily.MING))
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = mingObs.copy(eos = false)), ModelFamily.MING))
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = mingObs.copy(limit = true)), ModelFamily.MING))
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = mingObs.copy(patches = 0L)), ModelFamily.MING))
        assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(observation = mingObs.copy(totalMs = null)), ModelFamily.MING))
        assertEquals(Verdict.SUBGRAPH_ANOMALY, verdict(mingCheck.copy(observation = mingObs.copy(latentBad = 1L)), ModelFamily.MING))
        assertEquals(Verdict.ANCHOR_FAILED, verdict(mingCheck.copy(observation = mingObs.copy(anchorFailed = true)), ModelFamily.MING))
        assertEquals(Verdict.SYNTHESIS_FAILED, verdict(mingCheck.copy(outcome = Outcome.READ_FAILED), ModelFamily.MING))
        assertEquals(Verdict.ANCHOR_CONTAMINATED, verdict(mingCheck.copy(observation = mingObs.copy(anchorHealthy = false)), ModelFamily.MING))
        assertEquals(Verdict.STREAM_BOUNDARY_ARTIFACT, verdict(mingCheck.copy(observation = mingObs.copy(boundary = 1L)), ModelFamily.MING))
        assertEquals(
            Verdict.PCM_ANOMALY,
            verdict(mingCheck.copy(health = mingCheck.health!!.copy(hardJumpCount = 1L)), ModelFamily.MING),
        )
        assertEquals(
            Verdict.PCM_ANOMALY,
            verdict(mingCheck.copy(health = mingCheck.health!!.copy(peakAbs = 0)), ModelFamily.MING),
        )
        assertEquals(
            Verdict.PCM_ANOMALY,
            verdict(mingCheck.copy(health = mingCheck.health!!.copy(clipCount = 1L)), ModelFamily.MING),
        )

        // VOXCPM2 and UNKNOWN keep strict anchorHealthy and operator 1..5 requirements.
        for (family in listOf(ModelFamily.VOXCPM2, ModelFamily.UNKNOWN)) {
            assertEquals(Verdict.INCOMPLETE, verdict(mingCheck.copy(modelFamily = family), family))
            assertEquals(Verdict.INCOMPLETE, verdict(vox.copy(observation = voxObs.copy(anchorHealthy = null)), family))
            assertEquals(Verdict.INCOMPLETE, verdict(vox.copy(observation = voxObs.copy(ops = voxObs.ops.drop(1))), family))
            assertEquals(
                Verdict.SLOW_OR_FALLBACK,
                verdict(
                    vox.copy(observation = voxObs.copy(ops = listOf(voxObs.ops.first().copy(backend = Backend.CPU)) + voxObs.ops.drop(1))),
                    family,
                ),
            )
        }
    }

    @Test fun resolveDiagnosticSocIndexUsesCanonicalCodeAndFailsClosed() {
        assertEquals(-1, resolveDiagnosticSocIndex(null))

        val mt8799 = resolveDeviceModelGuideInfo(
            socModel = "MT8799",
            hardware = "mt8799",
            board = "mt6991",
            litertPluginBundled = true,
        )
        val mtIdx = resolveDiagnosticSocIndex(mt8799)
        assertTrue(mtIdx >= 0)
        assertEquals("MT6991", SOC_REGISTRY_SEEDS[mtIdx].canonicalCode)
        val mtSnap = diagnosticSnapshot(
            env.copy(socIndex = mtIdx, socVendor = SocVendor.MEDIATEK, socMatch = SocMatch.EXACT),
            EngineFacts(),
            emptyList(),
        )
        assertTrue(mtSnap.report.contains("soc=MT6991 soc_vendor=MEDIATEK soc_match=EXACT"))

        val sm8750ab = resolveDeviceModelGuideInfo(
            socModel = "SM8750-AB",
            hardware = "qcom",
            board = "sun",
        )
        val smIdx = resolveDiagnosticSocIndex(sm8750ab)
        assertTrue(smIdx >= 0)
        assertEquals("SM8750", SOC_REGISTRY_SEEDS[smIdx].canonicalCode)

        val conflict = mt8799.copy(canonicalSocCode = "", displaySocCode = "MT8799")
        assertEquals(-1, resolveDiagnosticSocIndex(conflict))
        val conflictSnap = diagnosticSnapshot(
            env.copy(socIndex = resolveDiagnosticSocIndex(conflict), socVendor = SocVendor.UNKNOWN, socMatch = SocMatch.NONE),
            EngineFacts(),
            emptyList(),
        )
        assertTrue(conflictSnap.report.contains("soc=UNKNOWN soc_vendor=UNKNOWN soc_match=NONE"))

        val unregisteredMtk = mt8799.copy(canonicalSocCode = "", displaySocCode = "MT6897", vendor = "mediatek")
        assertEquals(-1, resolveDiagnosticSocIndex(unregisteredMtk))
        val unregisteredSnap = diagnosticSnapshot(
            env.copy(socIndex = resolveDiagnosticSocIndex(unregisteredMtk), socVendor = SocVendor.MEDIATEK, socMatch = SocMatch.VENDOR_ONLY),
            EngineFacts(),
            emptyList(),
        )
        assertTrue(unregisteredSnap.report.contains("soc=UNKNOWN soc_vendor=MEDIATEK soc_match=VENDOR_ONLY"))
    }
}
