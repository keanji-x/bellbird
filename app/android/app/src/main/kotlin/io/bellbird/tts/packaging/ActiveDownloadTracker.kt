package io.bellbird.tts.packaging

import java.util.Collections

/**
 * Process-wide, thread-safe, JVM-testable tracker for the single active model download.
 *
 * Assigns a strictly monotonically increasing [seq] to every emitted event so async
 * `EventChannel` deliveries and `onListen` replays can never overwrite newer progress or
 * terminal states. Only non-terminal snapshots are retained as [currentSnapshot]; once a
 * download reaches a terminal state or is cleared by its owning token, [currentSnapshot]
 * becomes `null` so future subscribers never observe stale state.
 *
 * Locking invariant: listener callbacks are ALWAYS invoked outside [lock].
 */
internal class ActiveDownloadTracker {
    companion object {
        val shared = ActiveDownloadTracker()

        fun isTerminalState(state: String?): Boolean = when (state?.trim()) {
            "completed", "failed", "cancelled" -> true
            else -> false
        }

        fun buildEvent(
            state: String,
            fileName: String,
            downloadedBytes: Long = 0L,
            totalBytes: Long = -1L,
            progress: Double = 0.0,
            bytesPerSecond: Long = 0L,
            requestId: Int? = null,
            code: String? = null,
            initialized: Boolean? = null,
            requiresRestart: Boolean? = null,
            source: String? = null,
            sessionId: String? = null,
            currentFileIndex: Int? = null,
            totalFiles: Int? = null,
            importedCount: Int? = null,
        ): Map<String, Any?> = LinkedHashMap<String, Any?>(15).apply {
            if (!source.isNullOrBlank()) put("source", source.trim())
            put("state", state)
            put("fileName", fileName)
            put("downloadedBytes", downloadedBytes)
            put("totalBytes", totalBytes)
            put("progress", progress.coerceIn(0.0, 1.0))
            put("bytesPerSecond", bytesPerSecond.coerceAtLeast(0L))
            if (requestId != null) put("requestId", requestId)
            if (!code.isNullOrEmpty()) put("code", code)
            if (initialized != null) put("initialized", initialized)
            if (requiresRestart != null) put("requiresRestart", requiresRestart)
            if (!sessionId.isNullOrBlank()) put("sessionId", sessionId.trim())
            if (currentFileIndex != null) put("currentFileIndex", currentFileIndex.coerceAtLeast(1))
            if (totalFiles != null) put("totalFiles", totalFiles.coerceAtLeast(1))
            if (importedCount != null) put("importedCount", importedCount.coerceAtLeast(0))
        }
    }

    private val lock = Any()
    private val listeners = ArrayList<(Long, Map<String, Any?>) -> Unit>()
    private var latestSeq: Long = 0L
    private var activeToken: Any? = null

    @Volatile
    private var activeSnapshot: Map<String, Any?>? = null
    private var activeSeq: Long = 0L

    /**
     * Lock-free read of the current non-terminal download snapshot, or `null` if idle.
     */
    fun currentSnapshot(): Map<String, Any?>? = activeSnapshot

    /**
     * Synchronously registers a newly accepted install token and publishes its initial
     * snapshot (default `downloading` for online downloads, `copying` for local imports)
     * with a fresh monotonic `seq`.
     */
    fun begin(
        token: Any,
        fileName: String,
        expectedBytes: Long = -1L,
        requestId: Int? = null,
        source: String = "download",
        initialState: String = "downloading",
        sessionId: String? = null,
        currentFileIndex: Int? = null,
        totalFiles: Int? = null,
    ): Map<String, Any?> {
        val total = if (expectedBytes > 0L) expectedBytes else -1L
        val normalizedSource = source.trim().ifEmpty { "download" }
        val normalizedInitialState = initialState.trim().ifEmpty { "downloading" }
        val raw = if (normalizedSource == "local_import") {
            LinkedHashMap<String, Any?>(10).apply {
                put("source", normalizedSource)
                put("state", normalizedInitialState)
                put("progress", 0.0)
                if (requestId != null) put("requestId", requestId)
                if (!sessionId.isNullOrBlank()) put("sessionId", sessionId.trim())
                if (currentFileIndex != null) put("currentFileIndex", currentFileIndex.coerceAtLeast(1))
                if (totalFiles != null) put("totalFiles", totalFiles.coerceAtLeast(1))
            }
        } else {
            LinkedHashMap<String, Any?>(
                buildEvent(
                    state = normalizedInitialState,
                    fileName = fileName,
                    downloadedBytes = 0L,
                    totalBytes = total,
                    progress = 0.0,
                    bytesPerSecond = 0L,
                    requestId = requestId,
                    source = normalizedSource,
                    sessionId = sessionId,
                    currentFileIndex = currentFileIndex,
                    totalFiles = totalFiles,
                ),
            )
        }
        val seq: Long
        val immutable: Map<String, Any?>
        val snapshotListeners: List<(Long, Map<String, Any?>) -> Unit>
        synchronized(lock) {
            latestSeq += 1L
            seq = latestSeq
            raw["seq"] = seq
            immutable = Collections.unmodifiableMap(raw)
            activeToken = token
            activeSnapshot = immutable
            activeSeq = seq
            snapshotListeners = listeners.toList()
        }
        for (listener in snapshotListeners) {
            runCatching { listener(seq, immutable) }
        }
        return immutable
    }

    /**
     * Publishes a progress or terminal event for [token]. Events from any non-current or
     * already-cleared token are ignored and return `null` so stale workers can never
     * clobber a newer download.
     */
    fun update(token: Any, rawEvent: Map<String, Any?>): Map<String, Any?>? {
        val seq: Long
        val immutable: Map<String, Any?>
        val snapshotListeners: List<(Long, Map<String, Any?>) -> Unit>
        synchronized(lock) {
            if (activeToken !== token) return null
            val state = (rawEvent["state"] as? String)?.trim().orEmpty().ifEmpty { "downloading" }
            latestSeq += 1L
            seq = latestSeq
            val copy = LinkedHashMap<String, Any?>(rawEvent.size + 1)
            copy.putAll(rawEvent)
            copy["state"] = state
            copy["seq"] = seq
            immutable = Collections.unmodifiableMap(copy)
            if (isTerminalState(state)) {
                activeToken = null
                activeSnapshot = null
                activeSeq = 0L
            } else {
                activeSnapshot = immutable
                activeSeq = seq
            }
            snapshotListeners = listeners.toList()
        }
        for (listener in snapshotListeners) {
            runCatching { listener(seq, immutable) }
        }
        return immutable
    }

    /**
     * Atomically advances `seq`, clears [activeSnapshot] if and only if owned by [token], and
     * returns `(seq, immutableTerminalEvent)` without notifying listeners yet.
     *
     * Callers can stop foreground services and release single-flight locks before invoking
     * [dispatchEvent] so listeners retrying immediately never observe `BUSY`.
     */
    fun clearAndPrepareTerminal(
        token: Any,
        terminalEvent: Map<String, Any?>,
    ): Pair<Long, Map<String, Any?>>? {
        synchronized(lock) {
            if (activeToken !== token) return null
            activeToken = null
            val previous = activeSnapshot
            activeSnapshot = null
            activeSeq = 0L
            latestSeq += 1L
            val seq = latestSeq
            val state = (terminalEvent["state"] as? String)?.trim().orEmpty()
                .ifEmpty { "failed" }
            val copy = LinkedHashMap<String, Any?>(terminalEvent.size + 6)
            if (previous != null) {
                if (previous.containsKey("source")) {
                    copy.putIfAbsent("source", previous["source"])
                }
                if (previous.containsKey("fileName")) {
                    copy.putIfAbsent("fileName", previous["fileName"])
                }
                if (previous.containsKey("requestId")) {
                    copy.putIfAbsent("requestId", previous["requestId"])
                }
                if (previous.containsKey("sessionId")) {
                    copy.putIfAbsent("sessionId", previous["sessionId"])
                }
                if (previous.containsKey("currentFileIndex")) {
                    copy.putIfAbsent("currentFileIndex", previous["currentFileIndex"])
                }
                if (previous.containsKey("totalFiles")) {
                    copy.putIfAbsent("totalFiles", previous["totalFiles"])
                }
            }
            copy.putAll(terminalEvent)
            copy["state"] = state
            copy["seq"] = seq
            return seq to Collections.unmodifiableMap(copy)
        }
    }

    /**
     * Dispatches a previously prepared `(seq, event)` outside [lock].
     */
    fun dispatchEvent(seq: Long, event: Map<String, Any?>) {
        val snapshotListeners = synchronized(lock) { listeners.toList() }
        for (listener in snapshotListeners) {
            runCatching { listener(seq, event) }
        }
    }

    /**
     * Atomically clears the active snapshot if and only if it is still owned by [token].
     * When [terminalEvent] is provided, it is emitted with a fresh monotonic `seq` as the
     * final event for that download.
     */
    fun clear(token: Any, terminalEvent: Map<String, Any?>? = null): Map<String, Any?>? {
        if (terminalEvent == null) {
            synchronized(lock) {
                if (activeToken !== token) return null
                activeToken = null
                activeSnapshot = null
                activeSeq = 0L
            }
            return null
        }
        val prepared = clearAndPrepareTerminal(token, terminalEvent) ?: return null
        dispatchEvent(prepared.first, prepared.second)
        return prepared.second
    }

    /**
     * Registers an ordered listener receiving `(seq, event)`. If a non-terminal download is
     * currently active, its latest snapshot is immediately replayed outside [lock].
     */
    fun addOrderedListener(listener: (Long, Map<String, Any?>) -> Unit): () -> Unit {
        val replay: Map<String, Any?>?
        val replaySeq: Long
        synchronized(lock) {
            listeners.add(listener)
            replay = activeSnapshot
            replaySeq = activeSeq
        }
        if (replay != null) {
            runCatching { listener(replaySeq, replay) }
        }
        return {
            removeOrderedListener(listener)
        }
    }

    fun removeOrderedListener(listener: (Long, Map<String, Any?>) -> Unit) {
        synchronized(lock) {
            listeners.remove(listener)
        }
    }
}
