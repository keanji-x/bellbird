package io.bellbird.tts.engine

import android.app.ActivityManager
import android.os.Build
import io.bellbird.tts.BuildConfig
import io.bellbird.tts.diagnostics.JvmCrashBreadcrumb
import io.flutter.app.FlutterApplication
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.SecureRandom

/**
 * Process-level entry point shared by the main Activity, System TTS Service, and AIDL Engine
 * Service so process state summaries and uncaught JVM crash breadcrumbs are installed even when
 * a background service starts the process before [MainActivity].
 */
class BellbirdApplication : FlutterApplication() {
    companion object {
        internal const val SUMMARY_MAGIC_0: Byte = 0x42 // 'B'
        internal const val SUMMARY_MAGIC_1: Byte = 0x42 // 'B'
        internal const val SUMMARY_SCHEMA_VERSION: Byte = 1
        internal const val PROCESS_ROLE_MAIN_APP: Byte = 1
        internal const val SUMMARY_LENGTH = 16
        internal const val BOOT_ID_FILE_NAME = "last_boot_id.bin"
        internal const val BOOT_ID_LENGTH = 8

        @Volatile
        internal var currentBootId: Long = 0L
            private set

        @Volatile
        internal var previousBootId: Long = 0L
            private set

        /**
         * Reads the previous launch's 8-byte big-endian `bootId` from [file] if present and valid.
         * Returns `0L` if the file is missing, corrupt, unreadable, or stores `0L`.
         */
        internal fun readPreviousBootId(file: File): Long = runCatching {
            if (!file.isFile || file.length() != BOOT_ID_LENGTH.toLong()) {
                0L
            } else {
                val bytes = file.readBytes()
                if (bytes.size != BOOT_ID_LENGTH) {
                    0L
                } else {
                    ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN).long
                }
            }
        }.getOrDefault(0L)

        /**
         * Atomically persists [newBootId] to [file] via temp file + fsync + rename.
         * On any temp write or rename failure, the temp file is cleaned up and any existing [file]
         * is left completely intact (never truncated).
         */
        internal fun persistBootId(file: File, newBootId: Long) {
            val payload = ByteBuffer.allocate(BOOT_ID_LENGTH)
                .order(ByteOrder.BIG_ENDIAN)
                .putLong(newBootId)
                .array()

            val dir = file.parentFile ?: file.absoluteFile.parentFile ?: File(".")
            if (!dir.exists()) {
                runCatching { dir.mkdirs() }
            }
            val tmp = File(dir, "${file.name}.tmp")
            var wroteTemp = false
            var renamed = false
            try {
                FileOutputStream(tmp).use { out ->
                    wroteTemp = true
                    out.write(payload)
                    out.fd.sync()
                }
                renamed = tmp.renameTo(file)
            } catch (_: Throwable) {
                // Preserve any existing file untouched; temp cleanup happens in finally.
            } finally {
                if (!renamed && wroteTemp) {
                    runCatching {
                        if (tmp.isFile) tmp.delete()
                    }
                }
            }
        }

        /**
         * Reads the previous launch's 8-byte big-endian `bootId` from [file] if present and valid,
         * then atomically persists [newBootId] via temp file + fsync + rename.
         */
        internal fun rotateBootId(file: File, newBootId: Long): Long {
            val prev = readPreviousBootId(file)
            persistBootId(file, newBootId)
            return prev
        }

        internal fun encodeProcessStateSummary(
            coreCode: Int,
            bootId: Long,
            role: Byte = PROCESS_ROLE_MAIN_APP,
        ): ByteArray = ByteBuffer.allocate(SUMMARY_LENGTH)
            .order(ByteOrder.BIG_ENDIAN)
            .put(SUMMARY_MAGIC_0)
            .put(SUMMARY_MAGIC_1)
            .put(SUMMARY_SCHEMA_VERSION)
            .put(role)
            .putInt(coreCode)
            .putLong(bootId)
            .array()
    }

    override fun onCreate() {
        super.onCreate()
        val bootId = runCatching { SecureRandom().nextLong() }.getOrElse { System.nanoTime() }
        val nonZeroBootId = if (bootId == 0L) 1L else bootId
        val bootIdFile = File(noBackupFilesDir, BOOT_ID_FILE_NAME)
        val prevBootId = runCatching {
            readPreviousBootId(bootIdFile)
        }.getOrDefault(0L)
        previousBootId = prevBootId
        currentBootId = nonZeroBootId
        JvmCrashBreadcrumb.installHandler(this, coreCode = BuildConfig.VERSION_CODE, bootId = nonZeroBootId)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            runCatching {
                val manager = getSystemService(ActivityManager::class.java)
                val summary = encodeProcessStateSummary(
                    coreCode = BuildConfig.VERSION_CODE,
                    bootId = nonZeroBootId,
                )
                manager?.setProcessStateSummary(summary)
            }
        }
        Thread(
            { runCatching { persistBootId(bootIdFile, nonZeroBootId) } },
            "BellbirdBootIdPersist",
        ).apply {
            isDaemon = true
        }.start()
    }
}
