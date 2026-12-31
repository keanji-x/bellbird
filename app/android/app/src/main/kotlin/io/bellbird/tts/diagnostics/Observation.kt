package io.bellbird.tts.diagnostics


internal enum class Phase {
    IDLE, INIT_PLUGIN, OPEN_P0, OPEN_P1, OPEN_RES, OPEN_DIT, OPEN_ENC, ANCHOR_INIT,
    RUN_PREFILL, RUN_LM, RUN_DIT, RUN_VAE,
    OPEN_MING_DIT, OPEN_MING_WAVE, OPEN_MING_PREFILL, OPEN_MING_DECODE,
}
internal data class Breadcrumb(val phase: Phase, val count: Long)
internal fun previousBreadcrumb(word: Long): Breadcrumb? {
    if (word < 0) return null
    val phase = Phase.entries.getOrNull((word and 255).toInt()) ?: return null
    return Breadcrumb(phase, word ushr 8)
}

internal enum class Backend { MISSING, HTP, CPU, FAILED, PLUGIN, UNKNOWN }
internal enum class StreamLmBackend { UNKNOWN, ACCEL, CPU }
internal enum class Anchor { NONE, BUNDLED, COLD_GEN, CLONED, DESIGNED, UNKNOWN, IMPORTED }
internal enum class Verdict {
    HEALTHY, SUBGRAPH_ANOMALY, STREAM_BOUNDARY_ARTIFACT, ANCHOR_CONTAMINATED,
    SLOW_OR_FALLBACK, ENGINE_NOT_READY, INCOMPLETE, PCM_ANOMALY, SYNTHESIS_FAILED, ANCHOR_FAILED,
}

internal data class Operator(
    val id: Int, val backend: Backend, val major: Int, val minor: Int,
    val calls: Long, val peak: Double?, val rms: Double?, val bad: Long,
    val avgMs: Double?, val openFailed: Boolean,
) {
    // Unknown extensions retain a stable numeric identity. No plugin labels cross JNI.
    val label: String get() = when (id) {
        1 -> "base_lm.p0"
        2 -> "base_lm.p1"
        3 -> "res_lm"
        4 -> "locdit.b1"
        5 -> "locenc.b1"
        else -> "op_$id"
    }
}

internal data class Observation(
    val ops: List<Operator>,
    val anchorMs: Double, val prefillMs: Double, val lmMs: Double, val ditMs: Double, val vaeMs: Double,
    val patches: Long, val eos: Boolean, val limit: Boolean,
    val peak: Double, val tailPeak: Double, val latentBad: Long,
    val anchor: Anchor, val anchorPatches: Long, val anchorDb: Double?, val anchorJumps: Long?,
    val anchorHealthy: Boolean?, val style: Boolean, val speed: Int, val scaler: Boolean,
    val boundary: Long, val totalMs: Double?, val auditMs: Double,
    val firstPatchMs: Double?, val firstEmitMs: Double?, val setupMs: Double?, val anchorFailed: Boolean?,
    val streamLmBackend: StreamLmBackend = StreamLmBackend.UNKNOWN,
    val streamFallbackTriggered: Boolean? = null,
)

// Private v2 numeric wire format. Accept appended scalars and longer operator rows.
// Reject fractional tags, duplicates and truncated rows before creating a snapshot.
internal fun decodeObservation(a: DoubleArray?): Observation? {
    if (a == null || a.size !in 26..1024 || a[0] != 2.0) return null
    fun number(i: Int): Double = a[i].also { require(it.isFinite() && it >= 0) }
    fun count(i: Int, max: Long = 1L shl 52): Long {
        val n = number(i)
        require(n <= max && n.toLong().toDouble() == n)
        return n.toLong()
    }
    fun code(i: Int, max: Int = 65535) = count(i, max.toLong()).toInt()
    fun flag(i: Int) = code(i, 1) == 1
    return try {
        val header = code(1, a.size)
        val width = code(2, a.size)
        val rows = code(3, a.size)
        require(header >= 26 && width >= 10 && a.size == header + rows * width)
        fun time(i: Int) = if (header <= i || a[i] == -1.0) null else number(i)
        val seen = mutableSetOf<Int>()
        val ops = List(rows) { index ->
            val i = header + index * width
            val id = code(i)
            require(id > 0 && seen.add(id))
            val calls = count(i + 4)
            val rms = if (calls == 0L || a[i + 6].isNaN()) null else number(i + 6)
            Operator(
                id, Backend.entries.getOrNull(code(i + 1)) ?: Backend.UNKNOWN,
                code(i + 2, 999), code(i + 3, 999), calls,
                if (rms == null) null else number(i + 5), rms, count(i + 7),
                if (calls == 0L) null else number(i + 8), flag(i + 9),
            )
        }
        val streamLmBackend = if (header > 34) {
            when (code(34)) {
                1 -> StreamLmBackend.ACCEL
                2 -> StreamLmBackend.CPU
                else -> StreamLmBackend.UNKNOWN
            }
        } else {
            StreamLmBackend.UNKNOWN
        }
        val streamFallbackTriggered = if (header > 35) flag(35) else null
        Observation(
            ops, number(4), number(5), number(6), number(7), number(8),
            count(9), flag(10), flag(11), number(12), number(13), count(14),
            Anchor.entries.getOrNull(code(15)) ?: Anchor.UNKNOWN, count(16),
            a[17].takeIf { it.isFinite() }, if (a[18] == -1.0) null else count(18),
            if (a[19] == -1.0) null else flag(19), flag(20), code(21), flag(22),
            count(23), time(24), number(25), time(26), time(27), time(28),
            if (header > 29) flag(29) else null,
            streamLmBackend,
            streamFallbackTriggered,
        )
    } catch (_: IllegalArgumentException) {
        null
    }
}

internal fun verdict(s: StreamFacts, modelFamily: ModelFamily = ModelFamily.UNKNOWN): Verdict {
    val o = s.observation ?: return when {
        s.outcome == Outcome.OPEN_FAILED -> Verdict.ENGINE_NOT_READY
        s.outcome == Outcome.DONE && modelFamily == ModelFamily.MING -> Verdict.INCOMPLETE
        s.outcome == Outcome.DONE && modelFamily == ModelFamily.MUSIC -> {
            val pcm = s.health ?: return Verdict.INCOMPLETE
            when {
                pcm.peakAbs == 0 || pcm.hardJumpCount > 0 -> Verdict.PCM_ANOMALY
                s.elapsedMs != null && s.audioMs > 0.0 && s.elapsedMs > s.audioMs -> Verdict.SLOW_OR_FALLBACK
                else -> Verdict.HEALTHY
            }
        }
        else -> Verdict.SYNTHESIS_FAILED
    }
    if (o.ops.any { it.backend == Backend.FAILED || it.bad > 0 } || o.latentBad > 0)
        return Verdict.SUBGRAPH_ANOMALY
    if (o.anchorFailed == true) return Verdict.ANCHOR_FAILED
    if (s.outcome != Outcome.DONE) return Verdict.SYNTHESIS_FAILED
    val pcm = s.health ?: return Verdict.INCOMPLETE
    if (o.anchorHealthy == false) return Verdict.ANCHOR_CONTAMINATED
    if (o.boundary > 0) return Verdict.STREAM_BOUNDARY_ARTIFACT
    // Seam jumps were handled above. Remaining jumps are inside a block,
    // even when a sparse impulse never reaches a rail or raises a whole window's HF.
    if (pcm.hardJumpCount > 0 || pcm.peakAbs == 0 || pcm.clipCount > 0 || pcm.quarters.any {
            it != null && (it.hf ?: 0.0) >= 0.65 && it.db > -65
        }) return Verdict.PCM_ANOMALY
    // Ming uses built-in IP voices (anchorHealthy == null) and its own subgraphs
    // rather than VoxCPM2's fixed operator slots 1..5; require per-stream LM
    // acceleration and zero fault fallback instead.
    if (modelFamily == ModelFamily.MING) {
        if (o.limit || !o.eos || o.patches == 0L || o.totalMs == null ||
            s.firstPcmMs == null || !s.audioMs.isFinite() || s.audioMs <= 0.0 ||
            o.streamLmBackend == StreamLmBackend.UNKNOWN || o.streamFallbackTriggered == null)
            return Verdict.INCOMPLETE
        if (o.streamLmBackend != StreamLmBackend.ACCEL || o.streamFallbackTriggered ||
            o.totalMs > s.audioMs || s.firstPcmMs > 2000)
            return Verdict.SLOW_OR_FALLBACK
        return Verdict.HEALTHY
    }
    if (o.limit || !o.eos || o.patches == 0L || o.anchorHealthy == null || o.totalMs == null ||
        (1..5).any { id -> o.ops.none { it.id == id && it.calls > 0 && it.rms != null } })
        return Verdict.INCOMPLETE
    if (o.ops.any { it.id in 1..5 && it.backend != Backend.HTP } || o.totalMs > s.audioMs || (s.firstPcmMs ?: 0) > 2000)
        return Verdict.SLOW_OR_FALLBACK
    return Verdict.HEALTHY
}

internal fun StringBuilder.appendGraphs(ops: List<Operator>, inventory: Boolean = false) {
    for (op in ops) {
        val sdk = if (op.major == 0) "unknown" else "${op.major}.${op.minor}"
        append("${op.label} backend=${op.backend} sdk=$sdk open_failed=${op.openFailed}")
        if (!inventory) {
            append(" calls=${op.calls} max_abs=${op.peak.decimal(5)} rms=${op.rms.decimal(5)}")
            append(" nan_inf_count=${op.bad} avg_ms_per_call=${op.avgMs.decimal(3)}")
        }
        appendLine()
    }
}

internal fun StringBuilder.appendObservation(s: StreamFacts) {
    val o = s.observation
    val n = o?.patches?.takeIf { it > 0 }
    fun perPatch(ms: Double?) = (if (ms != null && n != null) ms / n else null).decimal(3)
    val totalMs = o?.totalMs ?: if (s.modelFamily == ModelFamily.MUSIC) benchmarkDurationMs(s) else null
    val rtf = if (s.audioMs > 0) totalMs?.div(s.audioMs) else null
    appendLine("total_ms=${totalMs.decimal(2)} audio_ms=${s.audioMs.decimal(2)} rtf=${rtf.decimal(3)}")
    appendLine("setup_ms=${o?.setupMs.decimal(2)} first_patch_ms=${o?.firstPatchMs.decimal(2)} first_emit_ms=${o?.firstEmitMs.decimal(2)}")
    appendLine("anchor_ms=${o?.anchorMs.decimal(2)} prefill_ms=${o?.prefillMs.decimal(2)}")
    appendLine("lm_ms_p=${perPatch(o?.lmMs)} dit_ms_p=${perPatch(o?.ditMs)} vae_ms_p=${perPatch(o?.vaeMs)}")
    appendLine("patches=${o?.patches ?: "unknown"} eos_stopped=${o?.eos ?: "unknown"} max_len_hit=${o?.limit ?: "unknown"}")
    val lm = o?.ops?.filter { it.id in 1..3 }?.takeIf { it.size == 3 }?.sumOf { it.bad }
    val dit = o?.ops?.find { it.id == 4 }?.bad
    appendLine("lm_nan_inf=${lm ?: "unknown"} dit_nan_inf=${dit ?: "unknown"} latent_nan_inf=${o?.latentBad ?: "unknown"}")
    appendLine("latent_peak=${o?.peak.decimal(4)} latent_tail_peak=${o?.tailPeak.decimal(4)}")
    appendLine("anchor_kind=${o?.anchor ?: "unknown"} anchor_patches=${o?.anchorPatches ?: "unknown"}")
    appendLine("anchor_rms_dbfs=${o?.anchorDb.decimal(1)} anchor_jumps=${o?.anchorJumps ?: "unknown"} anchor_healthy=${o?.anchorHealthy ?: "unknown"} anchor_audit_ms=${o?.auditMs.decimal(2)} anchor_failed=${o?.anchorFailed ?: "unknown"}")
    appendLine("style_applied=${o?.style ?: "unknown"} speed_x100=${o?.speed ?: "unknown"} wsola_active=${o?.scaler ?: "unknown"}")
    val total = s.health?.hardJumpCount
    val seams = o?.boundary?.takeIf { total != null && it <= total }
    val inside = if (seams == null || total == null) null else total - seams
    appendLine("boundary_jumps=${seams ?: "unknown"} intra_jumps=${inside ?: "unknown"}")
    repeat(4) { i ->
        val q = s.health?.quarters?.getOrNull(i)
        appendLine("tail_q${i + 1} samples=${q?.samples ?: 0} rms_dbfs=${q?.db.decimal(1)} hf_ratio=${q?.hf.decimal(3)} jumps=${q?.jumps ?: "unknown"}")
    }
    if (o != null) appendGraphs(o.ops)
}
