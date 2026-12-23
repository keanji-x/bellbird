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

/** Single-concurrency async tombstone parser with process-local cache and completion listeners. */
internal object NativeCrashTraceCache {
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BellbirdTombstone").apply { isDaemon = true }
    }
    private val openExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BellbirdTraceOpen").apply { isDaemon = true }
    }
    private val inFlight = AtomicBoolean(false)
    private val cachedSummary = AtomicReference<Pair<TraceCacheKey, NativeCrashSummary>?>(null)
    private val tracePresence = ConcurrentHashMap<ExitCandidateKey, Boolean>()
    private val listeners = CopyOnWriteArrayList<() -> Unit>()
    @Volatile
    private var lastCacheKey: TraceCacheKey? = null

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

    private fun openTraceBounded(
        openFn: () -> InputStream?,
        remainingMs: Long,
    ): Pair<InputStream?, Boolean> {
        val future = openExecutor.submit<InputStream?> {
            runCatching { openFn() }.getOrNull()
        }
        return try {
            future.get(remainingMs.coerceAtLeast(1L), TimeUnit.MILLISECONDS) to false
        } catch (_: TimeoutException) {
            future.cancel(true)
            null to true
        } catch (_: Throwable) {
            null to false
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
        executor.execute {
            try {
                var best: NativeCrashSummary? = null
                var openedCount = 0
                for (cand in ordered) {
                    if (openedCount >= maxTracesWithStream) break
                    val remainingBeforeOpen = (deadlineNanos - System.nanoTime()) / 1_000_000L
                    if (remainingBeforeOpen <= 0L) {
                        if (best == null) {
                            best = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match)
                        }
                        break
                    }
                    val cKey = candidateKey(cand)
                    if (cand.openTrace == null) {
                        tracePresence[cKey] = false
                        continue
                    }
                    // Include potentially blocking getTraceInputStream() inside the timeout budget.
                    val (stream, timedOut) = openTraceBounded(cand.openTrace, remainingBeforeOpen)
                    if (timedOut) {
                        if (best == null) {
                            best = NativeCrashSummary(NativeTraceState.TIMEOUT, match = cand.entry.match)
                        }
                        break
                    }
                    if (stream == null) {
                        tracePresence[cKey] = false
                        continue
                    }
                    tracePresence[cKey] = true
                    openedCount += 1
                    val remainingMs = ((deadlineNanos - System.nanoTime()) / 1_000_000L).coerceAtLeast(1L)
                    val parsed = runCatching {
                        stream.use {
                            TombstoneParser.parse(
                                it,
                                match = cand.entry.match,
                                timeoutMs = remainingMs,
                            )
                        }
                    }.getOrElse {
                        NativeCrashSummary(NativeTraceState.INVALID, match = cand.entry.match)
                    }
                    if (best == null || parsed.state == NativeTraceState.AVAILABLE ||
                        (best.state != NativeTraceState.AVAILABLE && parsed.frames.isNotEmpty())
                    ) {
                        best = parsed
                    }
                    if (parsed.state == NativeTraceState.AVAILABLE && parsed.frames.isNotEmpty()) {
                        break
                    }
                }
                cachedSummary.set(key to (best ?: NativeCrashSummary(NativeTraceState.NO_TRACE)))
                notifyListeners()
            } finally {
                inFlight.set(false)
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
