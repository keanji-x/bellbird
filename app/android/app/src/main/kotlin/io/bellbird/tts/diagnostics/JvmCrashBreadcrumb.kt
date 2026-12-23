package io.bellbird.tts.diagnostics

import android.content.Context
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

internal enum class CrashKind(val code: Int) {
    NONE(0),
    OOM(1),
    SECURITY(2),
    ILLEGAL_STATE(3),
    CLASS_CAST(4),
    NPE(5),
    IO(6),
    UNSATISFIED_LINK(7),
    INIT_ERROR(8),
    FGS(9),
    OTHER(10),
    ;

    companion object {
        fun fromCode(code: Int): CrashKind? = entries.firstOrNull { it.code == code }
    }
}

internal enum class CrashThread(val code: Int) {
    UNKNOWN(0),
    MAIN(1),
    WORKER(2),
    ASYNC_INIT(3),
    PREVIEW(4),
    MUSIC(5),
    TTS_BINDER(6),
    AIDL(7),
    OTHER(8),
    ;

    companion object {
        fun fromCode(code: Int): CrashThread? = entries.firstOrNull { it.code == code }
    }
}

internal enum class CrashSite(val code: Int) {
    UNKNOWN(0),
    MAIN_ACTIVITY(1),
    ENGINE_BRIDGE(2),
    BBPACK(3),
    DOWNLOAD_SVC(4),
    DOWNLOAD_MGR(5),
    MODELS_CH(6),
    DIAG_CH(7),
    VOICES_CH(8),
    PREVIEW(9),
    TTS_SVC(10),
    ENGINE_SVC(11),
    MUSIC(12),
    FRAMEWORK(13),
    OTHER(14),
    ;

    companion object {
        fun fromCode(code: Int): CrashSite? = entries.firstOrNull { it.code == code }
    }
}

internal data class JvmCrashRecord(
    val kind: CrashKind,
    val thread: CrashThread,
    val site: CrashSite,
    val coreCode: Int = 0,
    val bootId: Long = 0L,
)

internal fun classifyCrashKind(throwable: Throwable?): CrashKind {
    if (throwable == null) return CrashKind.NONE
    val simpleName = throwable.javaClass.simpleName
    return when {
        throwable is OutOfMemoryError -> CrashKind.OOM
        throwable is UnsatisfiedLinkError -> CrashKind.UNSATISFIED_LINK
        throwable is ExceptionInInitializerError || throwable is NoClassDefFoundError -> CrashKind.INIT_ERROR
        // Match specific FGS / RemoteService subclasses before broader parents like IllegalStateException.
        simpleName.contains("ForegroundService") ||
            simpleName == "RemoteServiceException" ||
            simpleName.contains("RemoteServiceException") -> CrashKind.FGS
        throwable is SecurityException -> CrashKind.SECURITY
        throwable is IllegalStateException -> CrashKind.ILLEGAL_STATE
        throwable is ClassCastException -> CrashKind.CLASS_CAST
        throwable is NullPointerException -> CrashKind.NPE
        throwable is IOException -> CrashKind.IO
        else -> CrashKind.OTHER
    }
}

internal fun classifyCrashThread(threadName: String?): CrashThread {
    if (threadName.isNullOrBlank()) return CrashThread.UNKNOWN
    return when {
        threadName == "main" -> CrashThread.MAIN
        threadName.startsWith("BellbirdWorker-") -> CrashThread.WORKER
        threadName.startsWith("BellbirdAsyncInit") -> CrashThread.ASYNC_INIT
        threadName.startsWith("BellbirdPreview") -> CrashThread.PREVIEW
        threadName.startsWith("BellbirdMusic") -> CrashThread.MUSIC
        threadName.startsWith("Binder:") -> CrashThread.TTS_BINDER
        threadName.startsWith("BellbirdAidl") -> CrashThread.AIDL
        else -> CrashThread.OTHER
    }
}

internal fun classifyCrashSite(stackTrace: Array<StackTraceElement>?): CrashSite {
    if (stackTrace.isNullOrEmpty()) return CrashSite.UNKNOWN
    val appFrame = stackTrace.firstOrNull { it.className.startsWith("io.bellbird.tts.") }
    if (appFrame != null) {
        val name = appFrame.className
        return when {
            name.contains(".MainActivity") -> CrashSite.MAIN_ACTIVITY
            name.contains(".EngineBridge") || name.contains(".engine.") -> CrashSite.ENGINE_BRIDGE
            name.contains(".packaging.Bbpack") || name.contains(".Bbpack") -> CrashSite.BBPACK
            name.contains(".ModelDownloadService") -> CrashSite.DOWNLOAD_SVC
            name.contains(".packaging.ModelDownload") ||
                name.contains(".packaging.LocalModel") ||
                name.contains(".ModelDownload") -> CrashSite.DOWNLOAD_MGR
            name.contains(".channels.ModelsChannelHandler") -> CrashSite.MODELS_CH
            name.contains(".channels.DiagnosticsChannelHandler") -> CrashSite.DIAG_CH
            name.contains(".channels.VoicesChannelHandler") -> CrashSite.VOICES_CH
            name.contains(".speech.PreviewPlayer") -> CrashSite.PREVIEW
            name.contains(".BellbirdTtsService") -> CrashSite.TTS_SVC
            name.contains(".BellbirdEngineService") -> CrashSite.ENGINE_SVC
            name.contains(".music.") || name.contains(".channels.MusicChannelHandler") -> CrashSite.MUSIC
            else -> CrashSite.OTHER
        }
    }
    val top = stackTrace.first().className
    return if (
        top.startsWith("android.") ||
        top.startsWith("java.") ||
        top.startsWith("javax.") ||
        top.startsWith("kotlin.") ||
        top.startsWith("dalvik.") ||
        top.startsWith("com.android.")
    ) {
        CrashSite.FRAMEWORK
    } else {
        CrashSite.OTHER
    }
}

/**
 * Minimal closed-enum JVM uncaught crash breadcrumb persisted in `noBackupFilesDir/jvm_crash.code`.
 * v2 layout (16 bytes, explicit stable numeric codes — never enum `.ordinal`):
 * `version(1B=2) + kind(1B) + thread(1B) + site(1B) + coreCode(4B BE) + bootId(8B BE)`.
 *
 * Guarantees:
 * - First uncaught exception in the process wins (never overwritten by cascading failures).
 * - Delayed consumption: reading does NOT immediately delete; cleared only when [confirmHealthyAndClear]
 *   is called after reaching a healthy state.
 * - ALWAYS chains to the previously installed default handler.
 */
internal object JvmCrashBreadcrumb {
    private const val FILE_NAME = "jvm_crash.code"
    private const val VERSION_V2: Byte = 2
    private const val V2_LEN = 16

    private val installLock = Any()
    private val installed = AtomicBoolean(false)
    private val wroteOnce = AtomicBoolean(false)
    @Volatile
    private var crashFile: File? = null
    @Volatile
    private var activeCoreCode: Int = 0
    @Volatile
    private var activeBootId: Long = 0L

    fun encode(record: JvmCrashRecord): ByteArray = ByteBuffer.allocate(V2_LEN)
        .order(ByteOrder.BIG_ENDIAN)
        .put(VERSION_V2)
        .put(record.kind.code.toByte())
        .put(record.thread.code.toByte())
        .put(record.site.code.toByte())
        .putInt(record.coreCode)
        .putLong(record.bootId)
        .array()

    fun decode(bytes: ByteArray?): JvmCrashRecord? {
        if (bytes == null || bytes.size != V2_LEN || bytes[0] != VERSION_V2) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        buf.get() // version
        val kind = CrashKind.fromCode(buf.get().toInt() and 0xFF) ?: return null
        val thread = CrashThread.fromCode(buf.get().toInt() and 0xFF) ?: return null
        val site = CrashSite.fromCode(buf.get().toInt() and 0xFF) ?: return null
        val coreCode = buf.int
        val bootId = buf.long
        if (kind == CrashKind.NONE && thread == CrashThread.UNKNOWN && site == CrashSite.UNKNOWN) {
            return null
        }
        return JvmCrashRecord(kind, thread, site, coreCode, bootId)
    }

    fun record(
        file: File,
        thread: Thread?,
        throwable: Throwable?,
        coreCode: Int = activeCoreCode,
        bootId: Long = activeBootId,
    ) {
        if (!wroteOnce.compareAndSet(false, true)) return
        try {
            val entry = JvmCrashRecord(
                kind = classifyCrashKind(throwable),
                thread = classifyCrashThread(thread?.name),
                site = classifyCrashSite(throwable?.stackTrace),
                coreCode = coreCode,
                bootId = bootId,
            )
            file.parentFile?.mkdirs()
            val encoded = encode(entry)
            val tmp = File(file.parentFile, "$FILE_NAME.tmp")
            tmp.writeBytes(encoded)
            if (!tmp.renameTo(file)) {
                file.writeBytes(encoded)
                tmp.delete()
            }
        } catch (_: Throwable) {
            // Best effort only; never mask the original crash.
        }
    }

    /** Delayed consumption: read previous crash without deleting it on first observation. */
    fun loadPrevious(file: File, currentBootId: Long = activeBootId): JvmCrashRecord? = runCatching {
        if (!file.isFile || file.length() != V2_LEN.toLong()) return@runCatching null
        val decoded = decode(file.readBytes()) ?: return@runCatching null
        if (currentBootId != 0L && decoded.bootId == currentBootId) return@runCatching null
        decoded
    }.getOrNull()

    /** Remove persisted previous crash breadcrumb once the engine reaches a confirmed healthy state. */
    fun confirmHealthyAndClear(file: File, currentBootId: Long = activeBootId) {
        runCatching {
            if (!file.isFile) return@runCatching
            val existing = loadPrevious(file, currentBootId = 0L)
            if (existing == null || currentBootId == 0L || existing.bootId != currentBootId) {
                file.delete()
            }
        }
    }

    /** Legacy immediate-consume helper kept for explicit test/cleanup callers. */
    fun consumePrevious(file: File): JvmCrashRecord? = runCatching {
        val decoded = loadPrevious(file, currentBootId = 0L)
        runCatching { file.delete() }
        decoded
    }.getOrNull()

    fun createHandler(
        fileProvider: () -> File?,
        previous: Thread.UncaughtExceptionHandler?,
    ): Thread.UncaughtExceptionHandler = Thread.UncaughtExceptionHandler { thread, throwable ->
        try {
            val target = fileProvider()
            if (target != null) {
                record(target, thread, throwable, activeCoreCode, activeBootId)
            }
        } catch (_: Throwable) {
            // Avoid Result allocation and guarantee chaining even under OOM.
        } finally {
            previous?.uncaughtException(thread, throwable)
        }
    }

    fun installHandler(
        file: File,
        coreCode: Int = 0,
        bootId: Long = 0L,
        getPrevious: () -> Thread.UncaughtExceptionHandler? = { Thread.getDefaultUncaughtExceptionHandler() },
        setDefault: (Thread.UncaughtExceptionHandler) -> Unit = { Thread.setDefaultUncaughtExceptionHandler(it) },
    ) {
        crashFile = file
        if (coreCode != 0) activeCoreCode = coreCode
        if (bootId != 0L) activeBootId = bootId
        synchronized(installLock) {
            if (installed.get()) return
            val previous = getPrevious()
            setDefault(createHandler(fileProvider = { crashFile }, previous = previous))
            installed.set(true)
        }
    }

    fun installHandler(context: Context, coreCode: Int = 0, bootId: Long = 0L) {
        runCatching { installHandler(File(context.noBackupFilesDir, FILE_NAME), coreCode, bootId) }
    }

    fun loadPrevious(context: Context): JvmCrashRecord? =
        runCatching { loadPrevious(File(context.noBackupFilesDir, FILE_NAME), activeBootId) }.getOrNull()

    fun confirmHealthyAndClear(context: Context) {
        runCatching { confirmHealthyAndClear(File(context.noBackupFilesDir, FILE_NAME), activeBootId) }
    }

    fun consumePrevious(context: Context): JvmCrashRecord? =
        runCatching { consumePrevious(File(context.noBackupFilesDir, FILE_NAME)) }.getOrNull()

    internal fun resetForTest() {
        crashFile = null
        activeCoreCode = 0
        activeBootId = 0L
        wroteOnce.set(false)
        installed.set(false)
    }
}
