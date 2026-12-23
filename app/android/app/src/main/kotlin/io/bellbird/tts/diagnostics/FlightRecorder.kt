package io.bellbird.tts.diagnostics

internal enum class DiagBackend { UNKNOWN, QNN, LITERT, VULKAN }

internal enum class DiagSubgraph {
    NONE,
    VOX_P0, VOX_P1, VOX_RES, VOX_DIT, VOX_ENC,
    MING_DIT, MING_FEEDBACK,
    MING_WAVE_0, MING_WAVE_1, MING_WAVE_2, MING_WAVE_3, MING_WAVE_4, MING_WAVE_5,
    MING_PREFILL_0, MING_PREFILL_1, MING_PREFILL_2, MING_PREFILL_3, MING_PREFILL_4, MING_PREFILL_5,
    MING_DECODE_0, MING_DECODE_1, MING_DECODE_2, MING_DECODE_3, MING_DECODE_4, MING_DECODE_5,
    ;

    companion object {
        fun fromCode(code: Int): DiagSubgraph = when (code) {
            1 -> VOX_P0
            2 -> VOX_P1
            3 -> VOX_RES
            4 -> VOX_DIT
            5 -> VOX_ENC
            10 -> MING_DIT
            11 -> MING_FEEDBACK
            12 -> MING_WAVE_0
            13 -> MING_WAVE_1
            14 -> MING_WAVE_2
            15 -> MING_WAVE_3
            16 -> MING_WAVE_4
            17 -> MING_WAVE_5
            18 -> MING_PREFILL_0
            19 -> MING_PREFILL_1
            20 -> MING_PREFILL_2
            21 -> MING_PREFILL_3
            22 -> MING_PREFILL_4
            23 -> MING_PREFILL_5
            24 -> MING_DECODE_0
            25 -> MING_DECODE_1
            26 -> MING_DECODE_2
            27 -> MING_DECODE_3
            28 -> MING_DECODE_4
            29 -> MING_DECODE_5
            else -> NONE
        }
    }
}

internal enum class PluginStep {
    NONE,
    PROBE,
    MANIFEST_VERIFY,
    MODEL_MMAP,
    CREATE_ENV,
    CREATE_MODEL,
    REFLECT_IO,
    CREATE_OPTIONS,
    WAIT_COMPILE_LOCK,
    COMPILE,
    CHECK_FULL_ACCELERATION,
    READ_DELEGATION_METRICS,
    ALLOC_INPUT,
    ALLOC_OUTPUT,
    MADVISE,
    OPEN_DONE,
    RUN,
    DESTROY,
}

internal enum class DispatchPresence { UNKNOWN, MISSING, PRESENT }

internal data class FlightEvent(
    val backend: DiagBackend,
    val subgraph: DiagSubgraph,
    val step: PluginStep,
    val dispatchPresent: DispatchPresence,
    val selectedAdapter: Int,
    val seq: Long,
)

internal data class FlightSummary(
    val version: Int,
    val legacyPhase: Phase,
    val legacyCount: Long,
    val bootId: Long,
    val active: FlightEvent?,
    val lastFailure: FlightEvent?,
    val accelStatus: Int,
    val vendorStatus: Int,
    val delegatedNodes: Int?,
    val totalNodes: Int?,
    val probeAttemptedBits: Long,
    val probeSuccessBits: Long,
    val graphsOpened: Int,
    val graphsExpected: Int,
    val probeDispatchPresent: DispatchPresence = DispatchPresence.UNKNOWN,
    val probeSelectedAdapter: Int = 0,
)

internal fun decodeFlightEvent(word: Long): FlightEvent? {
    if (word == 0L) return null
    val backendCode = (word and 0xFFL).toInt()
    val subgraphCode = ((word ushr 8) and 0xFFL).toInt()
    val stepCode = ((word ushr 16) and 0xFFL).toInt()
    val adapterDispatch = ((word ushr 24) and 0xFFL).toInt()
    val seq = (word ushr 32) and 0xFFFFFFFFL
    val backend = DiagBackend.entries.getOrNull(backendCode) ?: DiagBackend.UNKNOWN
    val step = PluginStep.entries.getOrNull(stepCode) ?: PluginStep.NONE
    val dispatch = DispatchPresence.entries.getOrNull(adapterDispatch and 0x03) ?: DispatchPresence.UNKNOWN
    val adapter = (adapterDispatch ushr 2) and 0x3F
    return FlightEvent(backend, DiagSubgraph.fromCode(subgraphCode), step, dispatch, adapter, seq)
}

internal fun decodeFlightRecorder(wire: LongArray?): FlightSummary? {
    if (wire == null || wire.size < 12) return null
    val version = wire[0].toInt()
    val legacy = previousBreadcrumb(wire[1]) ?: Breadcrumb(Phase.IDLE, 0L)
    val bootId = wire[2]
    val metaWord = wire[11].toInt()
    val graphsOpened = (metaWord ushr 16) and 0xFF
    val graphsExpected = (metaWord ushr 24) and 0xFF
    val probeDispatch = if (wire.size >= 13) {
        DispatchPresence.entries.getOrNull((wire[12] and 0x03L).toInt()) ?: DispatchPresence.UNKNOWN
    } else {
        DispatchPresence.UNKNOWN
    }
    val probeAdapter = if (wire.size >= 13) ((wire[12] ushr 2) and 0x3FL).toInt() else 0
    return FlightSummary(
        version = version,
        legacyPhase = legacy.phase,
        legacyCount = legacy.count,
        bootId = bootId,
        active = decodeFlightEvent(wire[3]),
        lastFailure = decodeFlightEvent(wire[4]),
        accelStatus = wire[5].toInt(),
        vendorStatus = wire[6].toInt(),
        delegatedNodes = wire[7].takeIf { it >= 0L }?.toInt(),
        totalNodes = wire[8].takeIf { it >= 0L }?.toInt(),
        probeAttemptedBits = wire[9] and 0xFFFFFFFFL,
        probeSuccessBits = wire[10] and 0xFFFFFFFFL,
        graphsOpened = graphsOpened,
        graphsExpected = graphsExpected,
        probeDispatchPresent = probeDispatch,
        probeSelectedAdapter = probeAdapter,
    )
}
