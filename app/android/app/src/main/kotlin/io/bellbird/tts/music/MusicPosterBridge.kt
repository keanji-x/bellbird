package io.bellbird.tts.music

import android.app.Activity
import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Looper
import android.provider.MediaStore
import androidx.core.content.FileProvider
import io.flutter.plugin.common.MethodChannel
import java.io.InputStream
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

internal interface DecodedRaster {
    val width: Int
    val height: Int
    fun readPixels(): IntArray?
    fun recycle()
}

/**
 * Zero-permission Android bridge for exporting/saving Braun radio posters,
 * sharing strictly-scoped temporary copies of `.wav` clips (never exposing
 * private directories or original filenames), picking gallery images via the
 * system Photo Picker, and handling incoming `ACTION_SEND` image share intents.
 */
internal class MusicPosterBridge(
    private val activity: Activity,
    @Suppress("UNUSED_PARAMETER") executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
    private val onPendingImported: () -> Unit = {},
    private val onImportQueueBusy: () -> Unit = {},
) {
    companion object {
        const val CODE_QUEUE_BUSY = "QUEUE_BUSY"
        const val REQ_PICK_POSTER = 0x5B21
        private const val MAX_PNG_SHARE_BYTES = MusicPosterPathGuard.MAX_POSTER_PNG_BYTES
        private const val START_ACTIVITY_WAIT_SECONDS = 2L

        /**
         * Launches a UI action synchronously with a shared `AtomicBoolean` race gate.
         * If waiting times out before the main-thread runnable claims the gate, the gate
         * is marked claimed so the late runnable aborts without popping UI unexpectedly.
         */
        internal fun launchWithTimeoutGate(
            waitTimeoutMs: Long,
            dispatchMain: (() -> Unit) -> Unit,
            isDestroyed: () -> Boolean,
            startAction: () -> Boolean,
        ): Boolean {
            if (isDestroyed()) return false
            val claimed = AtomicBoolean(false)
            val launched = AtomicBoolean(false)
            val latch = CountDownLatch(1)
            dispatchMain {
                try {
                    if (!isDestroyed() && claimed.compareAndSet(false, true)) {
                        launched.set(runCatching { startAction() }.getOrDefault(false))
                    }
                } finally {
                    latch.countDown()
                }
            }
            val completed = runCatching {
                latch.await(waitTimeoutMs, TimeUnit.MILLISECONDS)
            }.getOrDefault(false)
            if (!completed) {
                claimed.set(true)
                return false
            }
            return launched.get()
        }

        private val pendingQueue = BoundedFifoQueue<Map<String, Any?>>(
            MusicPosterPathGuard.MAX_PENDING_IMPORTS,
        )

        /** Enqueues a decoded poster payload in FIFO order (cap 4; never overwrites queued items). */
        fun enqueuePendingImportedPoster(map: Map<String, Any?>): Boolean =
            pendingQueue.enqueue(map)

        fun setPendingImportedPoster(map: Map<String, Any?>?) {
            if (map == null) {
                pendingQueue.clear()
            } else {
                pendingQueue.enqueue(map)
            }
        }

        fun consumePendingImportedPoster(): Map<String, Any?>? = pendingQueue.poll()

        fun pendingImportedCount(): Int = pendingQueue.size()

        /**
         * Single-open, bounded byte-snapshot, two-pass poster decoder.
         *
         * Crucial Android contract: `BitmapFactory.decodeByteArray(..., inJustDecodeBounds=true)`
         * ALWAYS returns `null`; callers must inspect `outWidth`/`outHeight` instead of checking
         * the return value for null.
         */
        internal fun decodePosterFromStream(
            openStream: () -> InputStream?,
            maxBytes: Int = MusicPosterPathGuard.MAX_IMPORT_IMAGE_BYTES,
            probeBounds: (ByteArray) -> Pair<Int, Int>,
            decodeBitmap: (ByteArray, Int) -> DecodedRaster?,
        ): Map<String, Any?>? = runCatching {
            val bytes = openStream()?.use { stream ->
                MusicPosterPathGuard.readBytesBounded(stream, maxBytes)
            } ?: return@runCatching null

            val (srcW, srcH) = probeBounds(bytes)
            if (srcW <= 0 || srcH <= 0) return@runCatching null

            val sampleSize = MusicPosterPathGuard.computeSampleSize(
                srcW,
                srcH,
                MusicPosterPathGuard.MAX_IMPORT_IMAGE_SIDE_PX,
            )
            val estW = MusicPosterPathGuard.estimatedSampledDim(srcW, sampleSize)
            val estH = MusicPosterPathGuard.estimatedSampledDim(srcH, sampleSize)
            if (estW > MusicPosterPathGuard.MAX_FINAL_DECODE_SIDE_PX ||
                estH > MusicPosterPathGuard.MAX_FINAL_DECODE_SIDE_PX ||
                estW * estH * 4L > MusicPosterPathGuard.MAX_DECODED_BYTES_GUARD
            ) {
                return@runCatching null
            }

            val raster = decodeBitmap(bytes, sampleSize) ?: return@runCatching null
            try {
                val w = raster.width
                val h = raster.height
                if (w <= 0 || h <= 0 ||
                    w > MusicPosterPathGuard.MAX_FINAL_DECODE_SIDE_PX ||
                    h > MusicPosterPathGuard.MAX_FINAL_DECODE_SIDE_PX ||
                    w.toLong() * h.toLong() * 4L > MusicPosterPathGuard.MAX_DECODED_BYTES_GUARD
                ) {
                    return@runCatching null
                }
                val pixels = raster.readPixels() ?: return@runCatching null
                val decoded = BraunPunchOpticalDecoder.decode(pixels, w, h) ?: return@runCatching null
                linkedMapOf(
                    "ok" to true,
                    "code" to "OK",
                    "tier" to decoded.tier.id,
                    "rotationDeg" to decoded.rotationDeg,
                    "payload" to decoded.payload.toMap(),
                )
            } finally {
                raster.recycle()
            }
        }.getOrNull()
    }

    private val appContext: Context = activity.applicationContext
    private var pendingPickResult: MethodChannel.Result? = null
    private val fileProviderAuthority: String get() = "${appContext.packageName}.fileprovider"

    // Dedicated single-thread bounded serial executor prevents concurrent decode OOM and ordering races.
    private val decodeExecutor: ExecutorService = ThreadPoolExecutor(
        1,
        1,
        30L,
        TimeUnit.SECONDS,
        ArrayBlockingQueue(MusicPosterPathGuard.MAX_PENDING_IMPORTS),
    ) { runnable ->
        Thread(runnable, "BellbirdPosterDecode").apply { isDaemon = true }
    }.apply { allowCoreThreadTimeOut(true) }

    fun sharePosterPng(pngBytes: ByteArray, fileNameHint: String): Pair<Boolean, String> {
        if (pngBytes.isEmpty() || pngBytes.size > MAX_PNG_SHARE_BYTES) {
            return false to "INVALID_SIZE"
        }
        return runCatching {
            val outFile = MusicPosterPathGuard.prepareSharedPosterFile(
                cacheDir = appContext.cacheDir,
                stemHint = fileNameHint,
            )
            outFile.writeBytes(pngBytes)
            MusicPosterPathGuard.pruneOldSharedPosters(outFile.parentFile!!)
            val uri = FileProvider.getUriForFile(appContext, fileProviderAuthority, outFile)
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "image/png"
                putExtra(Intent.EXTRA_STREAM, uri)
                clipData = ClipData.newUri(appContext.contentResolver, "Bellbird Radio Poster", uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooser = Intent.createChooser(sendIntent, null).apply {
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            if (launchChooserSync(chooser)) true to "OK" else false to "SHARE_FAILED"
        }.getOrElse { false to "SHARE_FAILED" }
    }

    fun savePosterToGallery(pngBytes: ByteArray, displayName: String): Pair<Boolean, String> {
        if (pngBytes.isEmpty() || pngBytes.size > MAX_PNG_SHARE_BYTES) {
            return false to "INVALID_SIZE"
        }
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            // API 28 fallback avoids requesting WRITE_EXTERNAL_STORAGE permission.
            val (ok, code) = sharePosterPng(pngBytes, displayName)
            return ok to if (ok) "SHARED_FALLBACK" else code
        }
        return runCatching {
            val safeName = "${MusicPosterPathGuard.sanitizeFileStem(displayName)}_${System.currentTimeMillis()}.png"
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, safeName)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Bellbird")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = appContext.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: return@runCatching false to "MEDIASTORE_INSERT_FAILED"
            try {
                val stream = resolver.openOutputStream(uri)
                    ?: error("null output stream")
                stream.use { out ->
                    out.write(pngBytes)
                    out.flush()
                }
                val writtenBytes = resolver.openAssetFileDescriptor(uri, "r")?.use { it.length } ?: -1L
                if (writtenBytes == 0L) {
                    runCatching { resolver.delete(uri, null, null) }
                    return@runCatching false to "SAVE_FAILED"
                }
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                val updated = resolver.update(uri, values, null, null)
                if (updated <= 0) {
                    runCatching { resolver.delete(uri, null, null) }
                    return@runCatching false to "SAVE_FAILED"
                }
                true to "OK"
            } catch (t: Throwable) {
                runCatching { resolver.delete(uri, null, null) }
                throw t
            }
        }.getOrElse { false to "SAVE_FAILED" }
    }

    fun shareTrackWav(kind: String, id: String, displayTitle: String): Pair<Boolean, String> {
        val srcWav = MusicPosterPathGuard.resolveShareableWav(appContext.filesDir, kind, id)
            ?: return false to "NOT_FOUND"
        return runCatching {
            val outWav = MusicPosterPathGuard.prepareSharedAudioFile(appContext.cacheDir)
            try {
                srcWav.inputStream().use { input ->
                    outWav.outputStream().use { output ->
                        input.copyTo(output)
                        output.flush()
                    }
                }
                if (outWav.length() <= 0L) {
                    runCatching { outWav.delete() }
                    return@runCatching false to "SHARE_FAILED"
                }
                MusicPosterPathGuard.pruneOldSharedAudio(outWav.parentFile!!)
            } catch (t: Throwable) {
                runCatching { outWav.delete() }
                throw t
            }
            val uri = FileProvider.getUriForFile(appContext, fileProviderAuthority, outWav)
            val cleanTitle = MusicPosterPathGuard.sanitizeFileStem(displayTitle, fallback = "bellbird_track")
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "audio/wav"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_TITLE, "$cleanTitle.wav")
                clipData = ClipData.newUri(appContext.contentResolver, "$cleanTitle.wav", uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooser = Intent.createChooser(sendIntent, null).apply {
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            if (launchChooserSync(chooser)) true to "OK" else false to "SHARE_FAILED"
        }.getOrElse { false to "SHARE_FAILED" }
    }

    private fun launchChooserSync(chooser: Intent): Boolean {
        if (activityDestroyed.get()) return false
        if (Looper.myLooper() == Looper.getMainLooper()) {
            return runCatching {
                activity.startActivity(chooser)
                true
            }.getOrDefault(false)
        }
        return launchWithTimeoutGate(
            waitTimeoutMs = START_ACTIVITY_WAIT_SECONDS * 1000L,
            dispatchMain = { block -> activity.runOnUiThread(block) },
            isDestroyed = activityDestroyed::get,
            startAction = {
                activity.startActivity(chooser)
                true
            },
        )
    }

    fun launchPosterPicker(result: MethodChannel.Result) {
        if (pendingPickResult != null) {
            result.success(mapOf("ok" to false, "code" to "BUSY"))
            return
        }
        pendingPickResult = result
        val intent = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            Intent(MediaStore.ACTION_PICK_IMAGES).apply {
                type = "image/*"
            }
        } else {
            Intent(Intent.ACTION_GET_CONTENT).apply {
                type = "image/*"
                addCategory(Intent.CATEGORY_OPENABLE)
            }
        }
        val launched = runCatching {
            activity.startActivityForResult(intent, REQ_PICK_POSTER)
            true
        }.getOrDefault(false)
        if (!launched) {
            // Fallback to ACTION_GET_CONTENT if vendor ROM lacks ACTION_PICK_IMAGES handler.
            val fallback = Intent(Intent.ACTION_GET_CONTENT).apply {
                type = "image/*"
                addCategory(Intent.CATEGORY_OPENABLE)
            }
            val okFallback = runCatching {
                activity.startActivityForResult(fallback, REQ_PICK_POSTER)
                true
            }.getOrDefault(false)
            if (!okFallback) {
                pendingPickResult = null
                result.success(mapOf("ok" to false, "code" to "PICKER_UNAVAILABLE"))
            }
        }
    }

    fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQ_PICK_POSTER) return false
        val reply = pendingPickResult ?: return true
        pendingPickResult = null
        val uri = if (resultCode == Activity.RESULT_OK) data?.data else null
        if (uri == null) {
            reply.success(mapOf("ok" to false, "code" to "CANCELLED"))
            return true
        }
        if (!MusicPosterPathGuard.isAllowedImportScheme(uri.scheme)) {
            reply.success(mapOf("ok" to false, "code" to "INVALID_URI"))
            return true
        }
        submitDecodeTask(
            onRejected = { reply.success(mapOf("ok" to false, "code" to CODE_QUEUE_BUSY)) },
        ) {
            val decoded = decodePosterFromUri(uri)
            activity.runOnUiThread {
                if (!activityDestroyed.get()) {
                    reply.success(decoded ?: mapOf("ok" to false, "code" to "DECODE_FAILED"))
                }
            }
        }
        return true
    }

    /** Handles cold-start or warm-start `ACTION_SEND` image share intents safely off the UI thread. */
    fun handleIncomingSendIntent(intent: Intent?): Boolean {
        if (intent == null || intent.action != Intent.ACTION_SEND) return false
        val type = intent.type.orEmpty()
        if (!type.startsWith("image/")) return false
        val streamUri: Uri? = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.extras?.get(Intent.EXTRA_STREAM) as? Uri
            }
        } catch (_: Throwable) {
            null
        }
        val uri: Uri = streamUri
            ?: runCatching {
                intent.clipData?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.uri
            }.getOrNull()
            ?: return false
        if (!MusicPosterPathGuard.isAllowedImportScheme(uri.scheme)) return false

        // Clear action so configuration changes never re-import the same poster twice.
        intent.action = null
        submitDecodeTask(onRejected = { notifyImportQueueBusy() }) {
            val decoded = decodePosterFromUri(uri)
            val payload = decoded ?: mapOf("ok" to false, "code" to "DECODE_FAILED")
            if (enqueuePendingImportedPoster(payload)) {
                activity.runOnUiThread {
                    if (!activityDestroyed.get()) onPendingImported()
                }
            } else {
                notifyImportQueueBusy()
            }
        }
        return true
    }

    private fun notifyImportQueueBusy() {
        activity.runOnUiThread {
            if (!activityDestroyed.get()) onImportQueueBusy()
        }
    }

    private fun submitDecodeTask(onRejected: () -> Unit, block: () -> Unit) {
        if (activityDestroyed.get()) {
            onRejected()
            return
        }
        try {
            decodeExecutor.execute(block)
        } catch (_: Throwable) {
            onRejected()
        }
    }

    fun onDestroy() {
        val stale = pendingPickResult
        pendingPickResult = null
        stale?.success(mapOf("ok" to false, "code" to "CANCELLED"))
        decodeExecutor.shutdownNow()
    }

    private fun decodePosterFromUri(uri: Uri): Map<String, Any?>? {
        if (!MusicPosterPathGuard.isAllowedImportScheme(uri.scheme)) return null
        val resolver = appContext.contentResolver
        return decodePosterFromStream(
            openStream = { resolver.openInputStream(uri) },
            probeBounds = { bytes ->
                val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                // Android contract: decodeByteArray returns null when inJustDecodeBounds = true.
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size, boundsOpts)
                boundsOpts.outWidth to boundsOpts.outHeight
            },
            decodeBitmap = { bytes, sampleSize ->
                val decodeOpts = BitmapFactory.Options().apply {
                    inSampleSize = sampleSize
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                    inScaled = false
                }
                val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decodeOpts)
                    ?: return@decodePosterFromStream null
                object : DecodedRaster {
                    override val width: Int get() = bitmap.width
                    override val height: Int get() = bitmap.height
                    override fun readPixels(): IntArray {
                        val out = IntArray(width * height)
                        bitmap.getPixels(out, 0, width, 0, 0, width, height)
                        return out
                    }
                    override fun recycle() {
                        bitmap.recycle()
                    }
                }
            },
        )
    }
}
