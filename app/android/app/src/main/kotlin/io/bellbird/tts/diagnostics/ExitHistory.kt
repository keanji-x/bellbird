package io.bellbird.tts.diagnostics

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import io.bellbird.tts.BellbirdApplication
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

internal enum class ExitImportance { FG, BG, OTHER }

internal enum class AgeBucket { LT_1M, LT_5M, LT_30M, LT_2H, LT_24H, OLDER, UNKNOWN }

internal enum class ExitMatch { EXACT, CORRELATED, UNATTRIBUTED }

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
    val traceAvailable: Boolean = false,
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
)

internal fun mapExitReason(reason: Int): Exit = when (reason) {
    ApplicationExitInfo.REASON_UNKNOWN -> Exit.UNKNOWN
    ApplicationExitInfo.REASON_LOW_MEMORY -> Exit.LOW_MEMORY
    ApplicationExitInfo.REASON_CRASH -> Exit.CRASH
    ApplicationExitInfo.REASON_CRASH_NATIVE -> Exit.CRASH_NATIVE
    ApplicationExitInfo.REASON_ANR -> Exit.ANR
    ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED -> Exit.USER
    // Android 12+ / 14+ REASON_SIGNALED (public constant value 2 on older APIs? No, 2 is EXIT_SELF;
    // REASON_SIGNALED is 2 in AOSP! Wait: ApplicationExitInfo.REASON_SIGNALED == 2.)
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

internal fun matchesProcessSummaryExact(summary: ByteArray?, expectedCoreCode: Int): Boolean {
    if (summary == null || summary.size != BellbirdApplication.SUMMARY_LENGTH) return false
    if (summary[0] != BellbirdApplication.SUMMARY_MAGIC_0 ||
        summary[1] != BellbirdApplication.SUMMARY_MAGIC_1 ||
        summary[2] != BellbirdApplication.SUMMARY_SCHEMA_VERSION
    ) {
        return false
    }
    val coreCode = ByteBuffer.wrap(summary, 4, 4).order(ByteOrder.BIG_ENDIAN).int
    return coreCode == expectedCoreCode
}

/**
 * 3-tier attribution matching:
 * 1. EXACT: valid `processStateSummary` matching magic, version, and [expectedCoreCode].
 * 2. CORRELATED: `summary == null` (typical AOSP `NativeTombstoneManager` native record) matching
 *    an EXACT record in memory by UID + PID + processName within 10s window.
 * 3. UNATTRIBUTED: remaining records (explicitly tagged, still eligible for tombstone parsing).
 */
internal fun attributeExitCandidates(
    raw: List<RawExitCandidate>,
    expectedCoreCode: Int,
    windowMs: Long = 10_000L,
): List<RawExitCandidate> {
    val exactAnchors = raw.filter { matchesProcessSummaryExact(it.summaryBytes, expectedCoreCode) }
    return raw.map { cand ->
        val match = when {
            matchesProcessSummaryExact(cand.summaryBytes, expectedCoreCode) -> ExitMatch.EXACT
            cand.summaryBytes == null && exactAnchors.any { anchor ->
                anchor.uid == cand.uid &&
                    anchor.pid == cand.pid &&
                    anchor.processName == cand.processName &&
                    abs(anchor.timestampMs - cand.timestampMs) <= windowMs
            } -> ExitMatch.CORRELATED
            else -> ExitMatch.UNATTRIBUTED
        }
        cand.copy(entry = cand.entry.copy(match = match))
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
    limit: Int = 2,
): List<RawExitCandidate> {
    val traceBearing = candidates.filter {
        it.entry.traceAvailable && (it.entry.exit == Exit.CRASH_NATIVE || it.entry.exit == Exit.SIGNALED)
    }
    return traceBearing
        .sortedBy {
            when (it.entry.match) {
                ExitMatch.EXACT -> 0
                ExitMatch.CORRELATED -> 1
                ExitMatch.UNATTRIBUTED -> 2
            }
        }
        .take(limit)
}

/** Single-concurrency async tombstone parser with process-local cache (never re-parses on refresh). */
internal object NativeCrashTraceCache {
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BellbirdTombstone").apply { isDaemon = true }
    }
    private val inFlight = AtomicBoolean(false)
    private val cachedSummary = AtomicReference<NativeCrashSummary?>(null)
    @Volatile
    private var lastCacheKey: Long = 0L

    fun current(): NativeCrashSummary? = cachedSummary.get()

    fun scheduleParseIfNeeded(candidates: List<RawExitCandidate>) {
        val selected = selectNativeTraceCandidates(candidates, limit = 2)
        if (selected.isEmpty()) {
            if (cachedSummary.get() == null) {
                cachedSummary.set(NativeCrashSummary(NativeTraceState.NO_TRACE))
            }
            return
        }
        val key = selected.fold(17L) { acc, c -> acc * 31L + c.timestampMs + c.pid.toLong() }
        if (key == lastCacheKey && cachedSummary.get() != null) return
        if (!inFlight.compareAndSet(false, true)) return
        lastCacheKey = key
        executor.execute {
            try {
                var best: NativeCrashSummary? = null
                for (cand in selected) {
                    val parsed = runCatching {
                        val stream = cand.openTrace?.invoke() ?: return@runCatching NativeCrashSummary(
                            NativeTraceState.NO_TRACE,
                            match = cand.entry.match,
                        )
                        stream.use { TombstoneParser.parse(it, match = cand.entry.match) }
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
                cachedSummary.set(best ?: NativeCrashSummary(NativeTraceState.NO_TRACE))
            } finally {
                inFlight.set(false)
            }
        }
    }

    internal fun resetForTest() {
        cachedSummary.set(null)
        lastCacheKey = 0L
        inFlight.set(false)
    }
}

internal fun queryHistoricalExitCandidates(
    context: Context,
    expectedCoreCode: Int,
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
        val hasTrace = runCatching {
            info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE ||
                info.reason == ApplicationExitInfo.REASON_SIGNALED
        }.getOrDefault(false)
        RawExitCandidate(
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
                traceAvailable = hasTrace,
                hint = runCatching { classifyExitHint(info.description) }.getOrDefault(ExitHint.NONE),
            ),
            pid = info.pid,
            uid = info.realUid,
            processName = info.processName.orEmpty(),
            timestampMs = info.timestamp,
            summaryBytes = runCatching { info.processStateSummary }.getOrNull(),
            openTrace = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && hasTrace) {
                { runCatching { info.traceInputStream }.getOrNull() }
            } else {
                null
            },
        )
    }
    return attributeExitCandidates(raw, expectedCoreCode) to lowMemSupported
}
