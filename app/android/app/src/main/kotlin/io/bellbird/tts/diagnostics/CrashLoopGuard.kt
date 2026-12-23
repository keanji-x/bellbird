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
 * interrupted native-open launches on the same `core_code`, auto-warmup is deferred so users can
 * always open Diagnostics, copy the report, or explicitly tap Retry.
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

    /**
     * Evaluate on startup whether the previous launch aborted inside a native-open phase.
     * Calling this multiple times in the same process is idempotent when [alreadyEvaluated] is handled
     * by the caller (`EngineBridge.installBreadcrumb`).
     */
    fun evaluatePrevious(
        file: File,
        currentCoreCode: Int,
        previousPhase: Phase?,
        previousExit: Exit?,
    ): RecoveryState = synchronized(lock) {
        val prev = readRecord(file)
        val sameVersion = prev != null && prev.coreCode == currentCoreCode
        val interruptedOpen = isNativeOpenPhase(previousPhase) && previousExit != Exit.USER
        val nextRecord = when {
            !sameVersion -> CrashLoopRecord(
                coreCode = currentCoreCode,
                consecutiveFailures = if (interruptedOpen) 1 else 0,
                lastPhase = if (interruptedOpen) previousPhase ?: Phase.IDLE else Phase.IDLE,
                deferred = false,
            )
            interruptedOpen -> {
                val count = prev!!.consecutiveFailures + 1
                CrashLoopRecord(
                    coreCode = currentCoreCode,
                    consecutiveFailures = count,
                    lastPhase = previousPhase ?: Phase.IDLE,
                    deferred = count >= FAILURE_THRESHOLD,
                )
            }
            prev!!.deferred -> prev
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

    fun markReady(file: File, currentCoreCode: Int) = synchronized(lock) {
        state = RecoveryState.NONE
        writeRecord(file, CrashLoopRecord(currentCoreCode, 0, Phase.IDLE, false))
    }

    fun file(context: Context): File = File(context.noBackupFilesDir, FILE_NAME)

    fun evaluatePrevious(context: Context, currentCoreCode: Int, previousPhase: Phase?, previousExit: Exit?): RecoveryState =
        evaluatePrevious(file(context), currentCoreCode, previousPhase, previousExit)

    fun clearForRetry(context: Context, currentCoreCode: Int) {
        clearForRetry(file(context), currentCoreCode)
    }

    fun markReady(context: Context, currentCoreCode: Int) {
        markReady(file(context), currentCoreCode)
    }

    fun isDeferred(): Boolean = state == RecoveryState.CRASH_LOOP
}
