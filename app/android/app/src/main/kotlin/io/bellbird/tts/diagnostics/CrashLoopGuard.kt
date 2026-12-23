package io.bellbird.tts.diagnostics

import android.content.Context
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal enum class RecoveryState {
    NONE,
    CRASH_LOOP,
}

internal data class CrashLoopRecord(
    val coreCode: Int,
    val consecutiveFailures: Int,
    val lastPhase: Phase,
    val deferred: Boolean,
)

/**
 * Pure closed-enum crash-loop recovery guard persisted in `noBackupFilesDir/crash_loop.bin` (12B).
 * Never deletes models or permanently blacklists a device: after [FAILURE_THRESHOLD] consecutive
 * crash interruptions in the **same** native-open phase on the **same** `core_code`, auto-warmup
 * is deferred so users can always open Diagnostics, copy the report, or explicitly tap Retry.
 */
internal object CrashLoopGuard {
    private const val FILE_NAME = "crash_loop.bin"
    private const val VERSION: Byte = 1
    private const val RECORD_LEN = 12
    const val FAILURE_THRESHOLD = 2

    private val lock = Any()
    @Volatile
    var state: RecoveryState = RecoveryState.NONE
        private set

    internal fun isNativeOpenPhase(phase: Phase?): Boolean = when (phase) {
        Phase.INIT_PLUGIN,
        Phase.OPEN_P0,
        Phase.OPEN_P1,
        Phase.OPEN_RES,
        Phase.OPEN_DIT,
        Phase.OPEN_ENC,
        Phase.OPEN_MING_DIT,
        Phase.OPEN_MING_WAVE,
        Phase.OPEN_MING_PREFILL,
        Phase.OPEN_MING_DECODE,
        -> true
        else -> false
    }

    // Fatal POSIX crash signals eligible to count toward crash-loop deferral.
    // Deliberately excludes SIGKILL (9), SIGTERM (15), and status=0 (LMK / force-stop / normal exit).
    private val FATAL_CRASH_SIGNALS = setOf(
        4,  // SIGILL
        6,  // SIGABRT
        7,  // SIGBUS
        8,  // SIGFPE
        11, // SIGSEGV
        31, // SIGSYS
    )

    /**
     * Only genuine crash exits count toward crash-loop deferral.
     * Excludes UNKNOWN, null, LOW_MEMORY, ANR, USER, OTHER, and non-fatal SIGNALED (e.g. SIGKILL=9 / status=0).
     */
    internal fun isCrashExit(exit: Exit?, exitStatus: Int = 0): Boolean = when (exit) {
        Exit.CRASH_NATIVE, Exit.CRASH -> true
        Exit.SIGNALED -> exitStatus in FATAL_CRASH_SIGNALS
        Exit.UNKNOWN, Exit.LOW_MEMORY, Exit.ANR, Exit.USER, Exit.OTHER, null -> false
    }

    fun encode(record: CrashLoopRecord): ByteArray = ByteBuffer.allocate(RECORD_LEN)
        .order(ByteOrder.BIG_ENDIAN)
        .put(VERSION)
        .putInt(record.coreCode)
        .putShort(record.consecutiveFailures.coerceIn(0, 0xFFFF).toShort())
        .put(record.lastPhase.ordinal.toByte())
        .put(if (record.deferred) 1.toByte() else 0.toByte())
        .put(0).put(0).put(0)
        .array()

    fun decode(bytes: ByteArray?): CrashLoopRecord? {
        if (bytes == null || bytes.size != RECORD_LEN || bytes[0] != VERSION) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        buf.get() // version
        val coreCode = buf.int
        val failures = buf.short.toInt() and 0xFFFF
        val phase = Phase.entries.getOrNull(buf.get().toInt() and 0xFF) ?: Phase.IDLE
        val deferred = buf.get().toInt() != 0
        return CrashLoopRecord(coreCode, failures, phase, deferred)
    }

    private fun readRecord(file: File): CrashLoopRecord? = runCatching {
        if (!file.isFile || file.length() != RECORD_LEN.toLong()) return@runCatching null
        decode(file.readBytes())
    }.getOrNull()

    private fun writeRecord(file: File, record: CrashLoopRecord) {
        runCatching {
            file.parentFile?.mkdirs()
            val tmp = File(file.parentFile, "$FILE_NAME.tmp")
            tmp.writeBytes(encode(record))
            if (!tmp.renameTo(file)) {
                file.writeBytes(encode(record))
                tmp.delete()
            }
        }
    }

    fun evaluatePrevious(
        file: File,
        currentCoreCode: Int,
        previousPhase: Phase?,
        previousExit: Exit?,
        previousExitStatus: Int = 0,
    ): RecoveryState = synchronized(lock) {
        val prev = readRecord(file)
        val sameVersion = prev != null && prev.coreCode == currentCoreCode
        val interruptedCrash =
            isNativeOpenPhase(previousPhase) && isCrashExit(previousExit, previousExitStatus)
        val nextRecord = when {
            // Upgrade or first run: always reset count to 0 so an older version never triggers deferral.
            !sameVersion -> CrashLoopRecord(
                coreCode = currentCoreCode,
                consecutiveFailures = 0,
                lastPhase = Phase.IDLE,
                deferred = false,
            )
            interruptedCrash -> {
                val targetPhase = previousPhase ?: Phase.IDLE
                val count = if (prev.lastPhase == targetPhase && prev.consecutiveFailures > 0) {
                    prev.consecutiveFailures + 1
                } else {
                    1
                }
                CrashLoopRecord(
                    coreCode = currentCoreCode,
                    consecutiveFailures = count,
                    lastPhase = targetPhase,
                    deferred = count >= FAILURE_THRESHOLD,
                )
            }
            prev.deferred -> prev
            else -> CrashLoopRecord(currentCoreCode, 0, Phase.IDLE, false)
        }
        writeRecord(file, nextRecord)
        val nextState = if (nextRecord.deferred) RecoveryState.CRASH_LOOP else RecoveryState.NONE
        state = nextState
        nextState
    }

    fun markDeferredForTest(value: RecoveryState) {
        state = value
    }

    fun clearForRetry(file: File, currentCoreCode: Int) = synchronized(lock) {
        state = RecoveryState.NONE
        writeRecord(file, CrashLoopRecord(currentCoreCode, 0, Phase.IDLE, false))
    }

    /**
     * Atomically consumes the deferred crash-loop state so concurrent/rapid Retry taps cannot
     * enqueue duplicate initialization attempts.
     */
    fun consumeDeferredForRetry(file: File, currentCoreCode: Int): Boolean = synchronized(lock) {
        if (state != RecoveryState.CRASH_LOOP) return@synchronized false
        state = RecoveryState.NONE
        writeRecord(file, CrashLoopRecord(currentCoreCode, 0, Phase.IDLE, false))
        true
    }

    fun markReady(file: File, currentCoreCode: Int) = synchronized(lock) {
        state = RecoveryState.NONE
        writeRecord(file, CrashLoopRecord(currentCoreCode, 0, Phase.IDLE, false))
    }

    fun file(context: Context): File = File(context.noBackupFilesDir, FILE_NAME)

    fun evaluatePrevious(
        context: Context,
        currentCoreCode: Int,
        previousPhase: Phase?,
        previousExit: Exit?,
        previousExitStatus: Int = 0,
    ): RecoveryState =
        evaluatePrevious(file(context), currentCoreCode, previousPhase, previousExit, previousExitStatus)

    fun clearForRetry(context: Context, currentCoreCode: Int) {
        clearForRetry(file(context), currentCoreCode)
    }

    fun consumeDeferredForRetry(context: Context, currentCoreCode: Int): Boolean =
        consumeDeferredForRetry(file(context), currentCoreCode)

    fun markReady(context: Context, currentCoreCode: Int) {
        markReady(file(context), currentCoreCode)
    }

    fun isDeferred(): Boolean = state == RecoveryState.CRASH_LOOP
}
