package io.bellbird.tts.diagnostics

import android.content.Context
import java.io.File
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean

internal enum class CrashKind {
    NONE,
    OOM,
    SECURITY,
    ILLEGAL_STATE,
    CLASS_CAST,
    NPE,
    IO,
    UNSATISFIED_LINK,
    INIT_ERROR,
    FGS,
    OTHER,
}

internal enum class CrashThread {
    UNKNOWN,
    MAIN,
    WORKER,
    ASYNC_INIT,
    PREVIEW,
    MUSIC,
    TTS_BINDER,
    AIDL,
    OTHER,
}

internal enum class CrashSite {
    UNKNOWN,
    MAIN_ACTIVITY,
    ENGINE_BRIDGE,
    BBPACK,
    DOWNLOAD_SVC,
    DOWNLOAD_MGR,
    MODELS_CH,
    DIAG_CH,
    VOICES_CH,
    PREVIEW,
    TTS_SVC,
    ENGINE_SVC,
    MUSIC,
    FRAMEWORK,
    OTHER,
}

internal data class JvmCrashRecord(
    val kind: CrashKind,
    val thread: CrashThread,
    val site: CrashSite,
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
 * Stores ONLY version + 3 enum ordinals (4 bytes). Never writes messages, class names, thread
 * names, or file paths, and ALWAYS chains to the previously installed default handler.
 */
internal object JvmCrashBreadcrumb {
    private const val FILE_NAME = "jvm_crash.code"
    private const val VERSION_BYTE: Byte = 1

    private val installLock = Any()
    private val installed = AtomicBoolean(false)
    @Volatile
    private var crashFile: File? = null

    fun encode(record: JvmCrashRecord): ByteArray = byteArrayOf(
        record.kind.ordinal.toByte(),
        record.thread.ordinal.toByte(),
        record.site.ordinal.toByte(),
        VERSION_BYTE,
    )

    fun decode(bytes: ByteArray?): JvmCrashRecord? {
        if (bytes == null || bytes.size != 4 || bytes[3] != VERSION_BYTE) return null
        val kind = CrashKind.entries.getOrNull(bytes[0].toInt() and 0xFF) ?: return null
        val thread = CrashThread.entries.getOrNull(bytes[1].toInt() and 0xFF) ?: return null
        val site = CrashSite.entries.getOrNull(bytes[2].toInt() and 0xFF) ?: return null
        if (kind == CrashKind.NONE && thread == CrashThread.UNKNOWN && site == CrashSite.UNKNOWN) {
            return null
        }
        return JvmCrashRecord(kind, thread, site)
    }

    fun record(file: File, thread: Thread?, throwable: Throwable?) {
        try {
            val entry = JvmCrashRecord(
                kind = classifyCrashKind(throwable),
                thread = classifyCrashThread(thread?.name),
                site = classifyCrashSite(throwable?.stackTrace),
            )
            file.parentFile?.mkdirs()
            file.writeBytes(encode(entry))
        } catch (_: Throwable) {
            // Best effort only; never mask the original crash.
        }
    }

    fun consumePrevious(file: File): JvmCrashRecord? = runCatching {
        if (!file.isFile) return@runCatching null
        val raw = if (file.length() == 4L) file.readBytes() else null
        runCatching { file.delete() }
        decode(raw)
    }.getOrNull()

    fun createHandler(
        fileProvider: () -> File?,
        previous: Thread.UncaughtExceptionHandler?,
    ): Thread.UncaughtExceptionHandler = Thread.UncaughtExceptionHandler { thread, throwable ->
        try {
            val target = fileProvider()
            if (target != null) {
                record(target, thread, throwable)
            }
        } catch (_: Throwable) {
            // Avoid Result allocation and guarantee chaining even under OOM.
        } finally {
            previous?.uncaughtException(thread, throwable)
        }
    }

    fun installHandler(
        file: File,
        getPrevious: () -> Thread.UncaughtExceptionHandler? = { Thread.getDefaultUncaughtExceptionHandler() },
        setDefault: (Thread.UncaughtExceptionHandler) -> Unit = { Thread.setDefaultUncaughtExceptionHandler(it) },
    ) {
        crashFile = file
        synchronized(installLock) {
            if (installed.get()) return
            val previous = getPrevious()
            setDefault(createHandler(fileProvider = { crashFile }, previous = previous))
            installed.set(true)
        }
    }

    fun installHandler(context: Context) {
        runCatching { installHandler(File(context.noBackupFilesDir, FILE_NAME)) }
    }

    fun consumePrevious(context: Context): JvmCrashRecord? =
        runCatching { consumePrevious(File(context.noBackupFilesDir, FILE_NAME)) }.getOrNull()

    internal fun resetForTest() {
        crashFile = null
        installed.set(false)
    }
}
