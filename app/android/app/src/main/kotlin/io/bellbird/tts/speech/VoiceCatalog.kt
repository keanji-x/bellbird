package io.bellbird.tts.speech

import io.bellbird.tts.EngineBridge
import io.bellbird.tts.roles.VoiceEntry

/** Serialize native reads through publication so an older list cannot overwrite a
 * newer mutation. Binder only reads the last complete snapshot, without waiting. */
internal class VoiceCatalog(private val load: () -> List<VoiceEntry>?) {
    @Volatile
    var snapshot: List<VoiceEntry> = emptyList()
        private set

    @Synchronized
    fun refresh(): List<VoiceEntry> {
        load()?.let { snapshot = it.toList() }
        return snapshot
    }

    @Synchronized
    fun clear() {
        snapshot = emptyList()
    }

    fun afterMutation(status: Int) {
        if (status == EngineBridge.STATUS_OK) refresh()
    }
}

/**
 * Thread-safe engine initialization gate and lock-free voice snapshot coordinator used by
 * [EngineBridge] and directly exercisable on the JVM without loading native libraries.
 *
 * Invariants:
 * - [listCachedVoices] is a single `@Volatile` snapshot read (`O(1)`, zero locks, zero JNI).
 * - [ensureInitialized] serializes initialization under [initLock] and publishes [voices] BEFORE
 *   setting `@Volatile initialized = true`.
 * - [triggerAsyncInit] coalesces concurrent callers, never blocks the caller, and auto-recovers
 *   after a failed cold start (e.g. model pack installed later) once [retryCooldownMs] elapses.
 */
internal class EngineInitGate(
    val voices: VoiceCatalog,
    private val retryCooldownMs: Long = DEFAULT_ASYNC_RETRY_COOLDOWN_MS,
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val launchAsync: (Runnable) -> Unit = { task ->
        Thread(task, "BellbirdAsyncInit").start()
    },
    private val onInitThrowable: (Throwable) -> Unit = {},
    private val onInitReady: () -> Unit = {},
    private val onPostInitRollback: () -> Unit = {},
) {
    companion object {
        const val DEFAULT_ASYNC_RETRY_COOLDOWN_MS = 2_000L
    }

    private val initLock = Any()
    private val stateLock = Any()

    @Volatile
    var initialized: Boolean = false
        private set

    private var initInProgress: Boolean = false
    private var asyncInFlight: Boolean = false
    private var lastFailureAtMs: Long? = null

    fun listCachedVoices(): List<VoiceEntry> = voices.snapshot

    /**
     * Non-blocking snapshot read for Binder metadata callbacks: returns the last published
     * immutable voice list without acquiring [initLock] or calling [VoiceCatalog.refresh].
     * When uninitialized, triggers background init once (subject to [retryCooldownMs] after
     * a failed attempt) so a later model-pack install self-recovers.
     */
    fun readCachedVoicesOrTriggerInit(runInit: () -> Boolean): List<VoiceEntry> {
        if (!initialized) {
            triggerAsyncInit(runInit)
        }
        return voices.snapshot
    }

    fun ensureInitialized(initializeLocked: () -> Boolean): Boolean {
        if (initialized) return true
        synchronized(initLock) {
            if (initialized) return true
            synchronized(stateLock) {
                initInProgress = true
            }
            var ok = false
            var initSucceeded = false
            try {
                ok = initializeLocked()
                if (ok) {
                    initSucceeded = true
                    // Publish the voice snapshot BEFORE releasing `@Volatile initialized = true`
                    // so any thread observing `initialized == true` sees the complete catalog.
                    voices.refresh()
                    synchronized(stateLock) {
                        lastFailureAtMs = null
                    }
                    initialized = true
                    runCatching { onInitReady() }
                }
                return ok
            } catch (t: Throwable) {
                ok = false
                if (initSucceeded && !initialized) {
                    runCatching { onPostInitRollback() }
                }
                runCatching { onInitThrowable(t) }
                return false
            } finally {
                synchronized(stateLock) {
                    if (!ok && !initialized) {
                        lastFailureAtMs = clockMs()
                    }
                    initInProgress = false
                }
            }
        }
    }

    /**
     * Atomically resets an already-initialized engine and re-initializes under [initLock].
     * [resetLocked] receives `clearState`, which MUST be invoked while the caller still holds its
     * stream/reset write lock so `initialized = false` and `voices.clear()` publish atomically
     * with native unload. If [resetLocked] returns `false` (e.g. an active synthesis stream is
     * running), `initialized = true` and the existing voice snapshot stay completely untouched.
     */
    fun reload(
        resetLocked: (clearState: () -> Unit) -> Boolean,
        initializeLocked: () -> Boolean,
    ): Boolean {
        synchronized(initLock) {
            synchronized(stateLock) {
                initInProgress = true
            }
            var ok = false
            var initSucceeded = false
            try {
                if (initialized) {
                    var cleared = false
                    val clearState = {
                        initialized = false
                        voices.clear()
                        cleared = true
                    }
                    if (!resetLocked(clearState)) {
                        return false
                    }
                    if (!cleared) {
                        clearState()
                    }
                }
                ok = initializeLocked()
                if (ok) {
                    initSucceeded = true
                    voices.refresh()
                    synchronized(stateLock) {
                        lastFailureAtMs = null
                    }
                    initialized = true
                    runCatching { onInitReady() }
                }
                return ok
            } catch (t: Throwable) {
                ok = false
                if (initSucceeded && !initialized) {
                    runCatching { onPostInitRollback() }
                }
                runCatching { onInitThrowable(t) }
                return false
            } finally {
                synchronized(stateLock) {
                    if (!ok && !initialized) {
                        lastFailureAtMs = clockMs()
                    }
                    initInProgress = false
                }
            }
        }
    }

    fun triggerAsyncInit(runInit: () -> Boolean): Boolean {
        if (initialized) return false
        val shouldLaunch = synchronized(stateLock) {
            if (initialized || initInProgress || asyncInFlight) return@synchronized false
            val prevFailure = lastFailureAtMs
            if (prevFailure != null && clockMs() - prevFailure in 0 until retryCooldownMs) {
                return@synchronized false
            }
            asyncInFlight = true
            true
        }
        if (!shouldLaunch) return false
        return try {
            launchAsync(Runnable {
                var ok = false
                try {
                    ok = runInit()
                } catch (t: Throwable) {
                    ok = false
                    runCatching { onInitThrowable(t) }
                } finally {
                    synchronized(stateLock) {
                        if (!ok && !initialized) {
                            lastFailureAtMs = clockMs()
                        }
                        asyncInFlight = false
                    }
                }
            })
            true
        } catch (t: Throwable) {
            runCatching { onInitThrowable(t) }
            synchronized(stateLock) {
                if (!initialized) {
                    lastFailureAtMs = clockMs()
                }
                asyncInFlight = false
            }
            false
        }
    }
}

/**
 * Generation-scoped cache of warmed voice IDs so A->B->A reloads, same-source reloads, and
 * stale async warmup completions can never leak warmed state across engine generations.
 */
internal class WarmedVoiceTracker(private val currentGeneration: () -> Long) {
    private val lock = Any()
    private var generation: Long = 0L
    private val voices = HashSet<String>()

    private fun advanceIfNewerLocked(gen: Long): Boolean {
        if (gen > generation) {
            voices.clear()
            generation = gen
        }
        return gen == generation
    }

    fun isWarmed(gen: Long, voiceId: String): Boolean {
        if (gen <= 0L || voiceId.isEmpty()) return false
        synchronized(lock) {
            if (!advanceIfNewerLocked(gen)) return false
            return voices.contains(voiceId)
        }
    }

    fun markIfMatches(expectedGen: Long, voiceId: String): Boolean {
        if (expectedGen <= 0L || voiceId.isEmpty()) return false
        synchronized(lock) {
            val activeGen = currentGeneration()
            if (activeGen != expectedGen) return false
            if (!advanceIfNewerLocked(expectedGen)) return false
            voices.add(voiceId)
            return true
        }
    }

    fun snapshot(gen: Long): List<String> = synchronized(lock) {
        if (gen <= 0L || !advanceIfNewerLocked(gen)) emptyList() else voices.sorted()
    }
}

/**
 * Monotonic sequence coordinator ensuring older slow-validating model switch requests never
 * overwrite preferences or reload over a newer request that already claimed a higher sequence.
 */
internal class ModelSwitchCoordinator(
    private val lock: Any = Any(),
    private val seq: java.util.concurrent.atomic.AtomicLong = java.util.concurrent.atomic.AtomicLong(0L),
) {
    fun allocateSeq(): Long = seq.incrementAndGet()

    fun <T> runIfLatest(requestSeq: Long, onSuperseded: () -> T, action: () -> T): T =
        synchronized(lock) {
            if (seq.get() != requestSeq) {
                return@synchronized onSuperseded()
            }
            action()
        }

    fun <T> runIfLatestOrForced(
        requestSeq: Long,
        force: () -> Boolean,
        onSuperseded: () -> T,
        action: () -> T,
    ): T = synchronized(lock) {
        if (!force() && seq.get() != requestSeq) {
            return@synchronized onSuperseded()
        }
        action()
    }
}

internal fun isLocalQttsTargetActive(
    ready: Boolean,
    activeSourceKey: String?,
    activeModelName: String?,
    activeLocalFileStamp: String?,
    targetFileName: String,
    expectedStamp: String,
): Boolean = ready &&
    activeSourceKey == "private_files" &&
    activeModelName == targetFileName &&
    expectedStamp.isNotEmpty() &&
    activeLocalFileStamp == expectedStamp

// Resolve the default against exactly the list published in engine info.
internal fun List<VoiceEntry>.resolveVoiceId(preferred: String, requested: String? = null): String {
    if (isEmpty()) return requested?.ifBlank { null } ?: VoicePreferences.DEFAULT_VOICE_ID
    if (!requested.isNullOrBlank() && any { it.voiceId == requested }) return requested
    return firstOrNull { it.voiceId == preferred }?.voiceId ?: first().voiceId
}
