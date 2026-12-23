package io.bellbird.tts

import android.app.ActivityManager
import android.os.Build
import io.bellbird.tts.diagnostics.JvmCrashBreadcrumb
import io.flutter.app.FlutterApplication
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

        @Volatile
        internal var currentBootId: Long = 0L
            private set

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
    }
}
