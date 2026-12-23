package io.bellbird.tts.diagnostics

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import io.bellbird.tts.engine.BellbirdApplication
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.SynchronousQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

internal enum class ExitImportance { FG, BG, OTHER }

internal enum class AgeBucket { LT_1M, LT_5M, LT_30M, LT_2H, LT_24H, OLDER, UNKNOWN }

internal enum class ExitMatch { EXACT, SAME_VERSION, CORRELATED, UNATTRIBUTED }

/** Closed-enum, zero-PII record rendered under `[EXIT_HISTORY]`. Never holds PID, UID, or timestamp. */
internal data class ExitHistoryEntry(
    val exit: Exit,
    val code: Int,
    val status: Int,
    val subreason: Int? = null,
    val importance: ExitImportance = ExitImportance.OTHER,
    val pssMb: Long? = null,
    val rssMb: Long? = null,
    val ageBucket: AgeBucket = AgeBucket.UNKNOWN,
    val match: ExitMatch = ExitMatch.UNATTRIBUTED,
    val traceAvailable: Boolean? = null,
    val hint: ExitHint = ExitHint.NONE,
)

/** Ephemeral in-memory correlation metadata (never stored in snapshot or emitted to reports). */
internal data class RawExitCandidate(
    val entry: ExitHistoryEntry,
    val pid: Int,
    val uid: Int,
    val processName: String,
    val timestampMs: Long,
    val summaryBytes: ByteArray?,
    val openTrace: (() -> InputStream?)?,
    val correlatedToExact: Boolean = false,
)

internal fun mapExitReason(reason: Int): Exit = when (reason) {
    ApplicationExitInfo.REASON_UNKNOWN -> Exit.UNKNOWN
    ApplicationExitInfo.REASON_LOW_MEMORY -> Exit.LOW_MEMORY
    ApplicationExitInfo.REASON_CRASH -> Exit.CRASH
    ApplicationExitInfo.REASON_CRASH_NATIVE -> Exit.CRASH_NATIVE
    ApplicationExitInfo.REASON_ANR -> Exit.ANR
    ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED -> Exit.USER
    ApplicationExitInfo.REASON_SIGNALED -> Exit.SIGNALED
    else -> Exit.OTHER
}

internal fun mapExitImportance(importance: Int): ExitImportance = when {
    importance in 100..200 -> ExitImportance.FG
    importance > 200 -> ExitImportance.BG
    else -> ExitImportance.OTHER
}

internal fun mapAgeBucket(nowMs: Long, timestampMs: Long): AgeBucket {
    if (timestampMs <= 0L || nowMs <= 0L) return AgeBucket.UNKNOWN
    val delta = nowMs - timestampMs
    if (delta < 0L) return AgeBucket.UNKNOWN
    return when {
        delta < 60_000L -> AgeBucket.LT_1M
        delta < 300_000L -> AgeBucket.LT_5M
        delta < 1_800_000L -> AgeBucket.LT_30M
        delta < 7_200_000L -> AgeBucket.LT_2H
        delta < 86_400_000L -> AgeBucket.LT_24H
        else -> AgeBucket.OLDER
    }
}

internal data class DecodedProcessSummary(
    val role: Byte,
    val coreCode: Int,
    val bootId: Long,
)

internal fun decodeProcessSummary(summary: ByteArray?): DecodedProcessSummary? {
    if (summary == null || summary.size != BellbirdApplication.SUMMARY_LENGTH) return null
    if (summary[0] != BellbirdApplication.SUMMARY_MAGIC_0 ||
        summary[1] != BellbirdApplication.SUMMARY_MAGIC_1 ||
        summary[2] != BellbirdApplication.SUMMARY_SCHEMA_VERSION
    ) {
        return null
    }
    val buf = ByteBuffer.wrap(summary).order(ByteOrder.BIG_ENDIAN)
    buf.position(3)
    val role = buf.get()
    val coreCode = buf.int
    val bootId = buf.long
    return DecodedProcessSummary(role = role, coreCode = coreCode, bootId = bootId)
}

internal fun matchesProcessSummaryExact(
    summary: ByteArray?,
    expectedCoreCode: Int,
    expectedBootId: Long = 0L,
    expectedRole: Byte = BellbirdApplication.PROCESS_ROLE_MAIN_APP,
): Boolean {
    val decoded = decodeProcessSummary(summary) ?: return false
    return decoded.role == expectedRole &&
        decoded.coreCode == expectedCoreCode &&
        expectedBootId != 0L &&
        decoded.bootId == expectedBootId
}

/**
 * 4-tier attribution matching:
 * 1. EXACT: valid `processStateSummary` matching magic, version, role, [expectedCoreCode], AND
 *    previous launch's persisted `bootId` (`noBackupFilesDir/last_boot_id.bin`, `expectedBootId != 0`).
 * 2. SAME_VERSION: valid summary matching magic, version, role, and [expectedCoreCode], when bootId
 *    is unavailable or belongs to an earlier launch of the same version.
 * 3. CORRELATED: `summary == null` (typical AOSP `NativeTombstoneManager` native record) matching
 *    an EXACT or SAME_VERSION record in memory by UID + PID + processName within 10s window.
 * 4. UNATTRIBUTED: remaining records (explicitly tagged, still eligible for tombstone parsing).
 */
internal fun attributeExitCandidates(
    raw: List<RawExitCandidate>,
    expectedCoreCode: Int,
    expectedBootId: Long = 0L,
    expectedRole: Byte = BellbirdApplication.PROCESS_ROLE_MAIN_APP,
    windowMs: Long = 10_000L,
): List<RawExitCandidate> {
    val exactAnchors = if (expectedBootId != 0L) {
        raw.filter {
            val d = decodeProcessSummary(it.summaryBytes)
            d != null &&
                d.role == expectedRole &&
                d.coreCode == expectedCoreCode &&
                d.bootId == expectedBootId
        }
    } else {
        emptyList()
    }
    val sameVersionAnchors = raw.filter {
        val d = decodeProcessSummary(it.summaryBytes)
        d != null && d.role == expectedRole && d.coreCode == expectedCoreCode
    }
    fun matchesAnyAnchor(cand: RawExitCandidate, anchors: List<RawExitCandidate>): Boolean =
        anchors.any { anchor ->
            anchor.uid == cand.uid &&
                anchor.pid == cand.pid &&
                anchor.processName == cand.processName &&
                abs(anchor.timestampMs - cand.timestampMs) <= windowMs
        }
    return raw.map { cand ->
        val decoded = decodeProcessSummary(cand.summaryBytes)
        var correlatedExact = false
        val match = when {
            decoded != null &&
                decoded.role == expectedRole &&
                decoded.coreCode == expectedCoreCode &&
                expectedBootId != 0L &&
                decoded.bootId == expectedBootId -> ExitMatch.EXACT
            decoded != null &&
                decoded.role == expectedRole &&
                decoded.coreCode == expectedCoreCode -> ExitMatch.SAME_VERSION
            cand.summaryBytes == null && matchesAnyAnchor(cand, exactAnchors) -> {
                correlatedExact = true
                ExitMatch.CORRELATED
            }
            cand.summaryBytes == null && matchesAnyAnchor(cand, sameVersionAnchors) -> ExitMatch.CORRELATED
            else -> ExitMatch.UNATTRIBUTED
        }
        cand.copy(
            entry = cand.entry.copy(match = match),
            correlatedToExact = correlatedExact,
        )
    }
}

/**
 * Reflection helper fixing the AOSP capitalization bug (`getSubReason` with capital `R`).
 * Gracefully returns null when hidden/blocked on an OS version or OEM ROM.
 */
internal fun readSubReasonReflective(target: Any): Int? = runCatching {
    target.javaClass.getMethod("getSubReason").invoke(target) as? Int
}.getOrNull()

internal fun selectNativeTraceCandidates(
    candidates: List<RawExitCandidate>,
): List<RawExitCandidate> {
    val nativeExits = candidates.filter {
        it.entry.exit == Exit.CRASH_NATIVE || it.entry.exit == Exit.SIGNALED
    }
    return nativeExits.sortedWith(
        compareBy<RawExitCandidate> {
            when {
                it.entry.match == ExitMatch.EXACT -> 0
                it.entry.match == ExitMatch.CORRELATED && it.correlatedToExact -> 1
                it.entry.match == ExitMatch.SAME_VERSION -> 2
                it.entry.match == ExitMatch.CORRELATED -> 3
                else -> 4
            }
        }.thenByDescending { it.timestampMs }
    )
}

/** Structural identity for one historical exit record (never stored in snapshot or emitted). */
internal data class ExitCandidateKey(
    val timestampMs: Long,
    val pid: Int,
    val uid: Int,
    val reasonCode: Int,
    val status: Int,
    val processName: String,
)

/** Collision-free structural cache key binding parsed trace summary to boot ID and ordered candidates. */
internal data class TraceCacheKey(
    val expectedBootId: Long,
    val candidates: List<Pair<ExitCandidateKey, ExitMatch>>,
)

/**
 * Selects the exit record attributed to the immediately preceding launch for crash-loop gating.
 * Never falls back to unrelated or stale launches (returns null when `expectedBootId == 0L`).
 */
internal fun selectPreviousBootExit(
    candidates: List<RawExitCandidate>,
    expectedBootId: Long,
): ExitHistoryEntry? {
    if (expectedBootId == 0L) return null
    val attributed = candidates.filter {
        it.entry.match == ExitMatch.EXACT || it.correlatedToExact
    }
    if (attributed.isEmpty()) return null
    // Prefer a native/signaled crash (EXACT or correlated tombstone) over a paired non-crash
    // summary from the same launch, then EXACT over correlated, then newest timestamp.
    return attributed.minWithOrNull(
        compareBy<RawExitCandidate>(
            {
                when (it.entry.exit) {
                    Exit.CRASH_NATIVE -> 0
                    Exit.SIGNALED -> 1
                    Exit.CRASH -> 2
                    else -> 3
                }
            },
            { if (it.entry.match == ExitMatch.EXACT) 0 else 1 },
            { -it.timestampMs },
        ),
    )?.entry
}

/** Single-concurrency async tombstone parser with process-local cache and completion listeners. */
internal object NativeCrashTraceCache {
    private val coordinator = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BellbirdTombstoneCoord").apply { isDaemon = true }
    }
    private val ioExecutor = ThreadPoolExecutor(
        0,
        4,
        30L,
        TimeUnit.SECONDS,
        SynchronousQueue(),
    ) { r ->
        Thread(r, "BellbirdTraceIO").apply { isDaemon = true }
    }
    private const val MAX_TRACE_PRESENCE_ENTRIES = 64
    private val inFlight = AtomicBoolean(false)
    private val cachedSummary = AtomicReference<Pair<TraceCacheKey, NativeCrashSummary>?>(null)
    private val tracePresence = ConcurrentHashMap<ExitCandidateKey, Boolean>()
    private val listeners = CopyOnWriteArrayList<() -> Unit>()
    @Volatile
    private var lastCacheKey: TraceCacheKey? = null

    private fun recordTracePresence(key: ExitCandidateKey, available: Boolean) {
        if (tracePresence.size >= MAX_TRACE_PRESENCE_ENTRIES && !tracePresence.containsKey(key)) {
            tracePresence.clear()
        }
        tracePresence[key] = available
    }

    private data class CandidateTraceOutcome(
        val streamOpened: Boolean,
        val summary: NativeCrashSummary?,
        val timedOut: Boolean = false,
    )

    private fun candidateKey(c: RawExitCandidate): ExitCandidateKey = ExitCandidateKey(
        timestampMs = c.timestampMs,
        pid = c.pid,
        uid = c.uid,
        reasonCode = c.entry.code,
        status = c.entry.status,
        processName = c.processName,
    )

    /**
     * Compute the deterministic, collision-free attribution cache key covering `expectedBootId`
     * and each native candidate's structural identity + attribution match.
     */
    fun computeCacheKey(
        candidates: List<RawExitCandidate>,
        expectedBootId: Long = 0L,
    ): TraceCacheKey {
        val ordered = selectNativeTraceCandidates(candidates)
        return TraceCacheKey(
            expectedBootId = expectedBootId,
            candidates = ordered.map { candidateKey(it) to it.entry.match },
        )
    }

    /**
     * Executes open + bounded read + parse + close on a cancellable worker future watched by an
     * independent coordinator deadline so a blocking Binder/pipe read() or close() can never wedge
     * the coordinator or hold [inFlight] indefinitely.
     */
    private fun runCandidateBounded(
        cand: RawExitCandidate,
        deadlineNanos: Long,
    ): CandidateTraceOutcome {
        val openFn = cand.openTrace ?: return CandidateTraceOutcome(streamOpened = false, summary = null)
        val remainingMs = (deadlineNanos - System.nanoTime()) / 1_000_000L
        if (remainingMs <= 0L) {
            return CandidateTraceOutcome(
                streamOpened = false,
                summary = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match),
                timedOut = true,
            )
        }
        val cancelled = AtomicBoolean(false)
        val future = runCatching {
            ioExecutor.submit<CandidateTraceOutcome> {
                val stream = try {
                    openFn()
                } catch (_: Throwable) {
                    return@submit CandidateTraceOutcome(streamOpened = false, summary = null)
                }
                if (stream == null) {
                    return@submit CandidateTraceOutcome(streamOpened = false, summary = null)
                }
                if (cancelled.get() || Thread.currentThread().isInterrupted) {
                    runCatching { stream.close() }
                    return@submit CandidateTraceOutcome(streamOpened = true, summary = null, timedOut = true)
                }
                val parsed = try {
                    val remainingForParse = ((deadlineNanos - System.nanoTime()) / 1_000_000L).coerceAtLeast(1L)
                    stream.use {
                        TombstoneParser.parse(
                            it,
                            match = cand.entry.match,
                            timeoutMs = remainingForParse,
                        )
                    }
                } catch (_: Throwable) {
                    runCatching { stream.close() }
                    NativeCrashSummary(NativeTraceState.INVALID, match = cand.entry.match)
                }
                CandidateTraceOutcome(streamOpened = true, summary = parsed)
            }
        }.getOrElse {
            return CandidateTraceOutcome(
                streamOpened = false,
                summary = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match),
                timedOut = true,
            )
        }
        return try {
            future.get(remainingMs.coerceAtLeast(1L), TimeUnit.MILLISECONDS)
        } catch (_: TimeoutException) {
            cancelled.set(true)
            future.cancel(true)
            CandidateTraceOutcome(
                streamOpened = false,
                summary = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match),
                timedOut = true,
            )
        } catch (_: InterruptedException) {
            cancelled.set(true)
            future.cancel(true)
            CandidateTraceOutcome(
                streamOpened = false,
                summary = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match),
                timedOut = true,
            )
        } catch (_: Throwable) {
            cancelled.set(true)
            future.cancel(true)
            CandidateTraceOutcome(
                streamOpened = false,
                summary = NativeCrashSummary(NativeTraceState.INVALID, match = cand.entry.match),
            )
        }
    }

    fun addListener(listener: () -> Unit): () -> Unit {
        listeners.add(listener)
        return { listeners.remove(listener) }
    }

    private fun notifyListeners() {
        for (l in listeners) {
            runCatching { l() }
        }
    }

    fun observedTraceAvailability(c: RawExitCandidate): Boolean? = tracePresence[candidateKey(c)]

    fun current(expectedKey: TraceCacheKey): NativeCrashSummary? =
        cachedSummary.get()?.takeIf { it.first == expectedKey }?.second

    fun scheduleParseIfNeeded(
        candidates: List<RawExitCandidate>,
        expectedBootId: Long = 0L,
        totalBudgetMs: Long = TombstoneParser.DEFAULT_TIMEOUT_MS,
        maxTracesWithStream: Int = 2,
    ) {
        val ordered = selectNativeTraceCandidates(candidates)
        // Include expectedBootId + per-candidate match so stale cached traces from an older boot
        // can never be misattributed to a newer crash.
        val key = computeCacheKey(candidates, expectedBootId)
        if (ordered.isEmpty()) {
            lastCacheKey = key
            cachedSummary.set(key to NativeCrashSummary(NativeTraceState.NO_TRACE))
            return
        }
        val existing = cachedSummary.get()
        if (key == lastCacheKey && existing != null && existing.first == key) return
        if (!inFlight.compareAndSet(false, true)) return
        lastCacheKey = key
        val deadlineNanos = System.nanoTime() + totalBudgetMs * 1_000_000L
        coordinator.execute {
            var published = false
            try {
                var best: NativeCrashSummary? = null
                var openedCount = 0
                for (cand in ordered) {
                    if (openedCount >= maxTracesWithStream) break
                    val remainingBeforeOpen = (deadlineNanos - System.nanoTime()) / 1_000_000L
                    if (remainingBeforeOpen <= 0L) {
                        if (best == null || best.state != NativeTraceState.AVAILABLE) {
                            best = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match)
                        }
                        break
                    }
                    val cKey = candidateKey(cand)
                    if (cand.openTrace == null) {
                        recordTracePresence(cKey, false)
                        continue
                    }
                    // Include blocking open, read(), parse(), and close() under one independent deadline.
                    val outcome = runCandidateBounded(cand, deadlineNanos)
                    if (outcome.timedOut) {
                        if (best == null || best.state != NativeTraceState.AVAILABLE) {
                            best = outcome.summary
                                ?: NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match)
                        }
                        break
                    }
                    recordTracePresence(cKey, outcome.streamOpened)
                    if (!outcome.streamOpened) {
                        continue
                    }
                    openedCount += 1
                    val parsed = outcome.summary
                        ?: NativeCrashSummary(NativeTraceState.INVALID, match = cand.entry.match)
                    if (best == null ||
                        parsed.state == NativeTraceState.AVAILABLE ||
                        (best.state != NativeTraceState.AVAILABLE &&
                            (parsed.state == NativeTraceState.TIMEOUT || parsed.frames.isNotEmpty()))
                    ) {
                        best = parsed
                    }
                    if (parsed.state == NativeTraceState.TIMEOUT ||
                        (parsed.state == NativeTraceState.AVAILABLE && parsed.frames.isNotEmpty())
                    ) {
                        break
                    }
                }
                cachedSummary.set(key to (best ?: NativeCrashSummary(NativeTraceState.NO_TRACE)))
                published = true
            } finally {
                inFlight.set(false)
            }
            if (published) {
                notifyListeners()
            }
        }
    }

    internal fun resetForTest() {
        cachedSummary.set(null)
        tracePresence.clear()
        lastCacheKey = null
        inFlight.set(false)
    }
}

internal fun queryHistoricalExitCandidates(
    context: Context,
    expectedCoreCode: Int,
    expectedBootId: Long = 0L,
    nowMs: Long = System.currentTimeMillis(),
): Pair<List<RawExitCandidate>, Boolean?> {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
        return emptyList<RawExitCandidate>() to null
    }
    val manager = context.getSystemService(ActivityManager::class.java)
        ?: return emptyList<RawExitCandidate>() to null
    val lowMemSupported = runCatching { ActivityManager.isLowMemoryKillReportSupported() }.getOrNull()
    val infos = runCatching {
        manager.getHistoricalProcessExitReasons(context.packageName, 0, 32)
    }.getOrDefault(emptyList())
    val raw = infos.map { info ->
        val isNative = runCatching {
            info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE ||
                info.reason == ApplicationExitInfo.REASON_SIGNALED
        }.getOrDefault(false)
        val cand = RawExitCandidate(
            entry = ExitHistoryEntry(
                exit = mapExitReason(info.reason),
                code = info.reason,
                status = info.status,
                subreason = readSubReasonReflective(info),
                importance = mapExitImportance(info.importance),
                pssMb = runCatching { info.pss.takeIf { it >= 0L }?.div(1024L) }.getOrNull(),
                rssMb = runCatching { info.rss.takeIf { it >= 0L }?.div(1024L) }.getOrNull(),
                ageBucket = mapAgeBucket(nowMs, info.timestamp),
                match = ExitMatch.UNATTRIBUTED,
                traceAvailable = if (isNative) null else false,
                hint = runCatching { classifyExitHint(info.description) }.getOrDefault(ExitHint.NONE),
            ),
            pid = info.pid,
            uid = info.realUid,
            processName = info.processName.orEmpty(),
            timestampMs = info.timestamp,
            summaryBytes = runCatching { info.processStateSummary }.getOrNull(),
            openTrace = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && isNative) {
                { runCatching { info.traceInputStream }.getOrNull() }
            } else {
                null
            },
        )
        val observed = NativeCrashTraceCache.observedTraceAvailability(cand)
        if (observed != null) {
            cand.copy(entry = cand.entry.copy(traceAvailable = observed))
        } else {
            cand
        }
    }
    return attributeExitCandidates(raw, expectedCoreCode, expectedBootId = expectedBootId) to lowMemSupported
}
