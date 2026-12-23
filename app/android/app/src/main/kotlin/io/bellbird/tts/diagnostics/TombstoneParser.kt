package io.bellbird.tts.diagnostics

import java.io.InputStream
import java.util.Locale

internal enum class NativeTraceState {
    AVAILABLE,
    NO_TRACE,
    TRUNCATED,
    INVALID,
    TIMEOUT,
    UNSUPPORTED,
}

internal enum class FaultAddrClass {
    ABSENT,
    NULL,
    NEAR_NULL,
    OTHER,
}

internal enum class AbortHint {
    NONE,
    CHECK_FAIL,
    OOM,
    NULL_DEREF,
    SEGV_MAPERR,
    SEGV_ACCERR,
    SIGABRT_FORTIFY,
    SIGABRT_CXX,
    SIGABRT_ART,
    SELINUX_OR_PERM,
    NEURON_SERVICE,
    APUSYS,
    INVALID_ARGUMENT,
    UNSUPPORTED,
    OTHER,
}

internal enum class NativeLib {
    VOICE_ENGINE,
    VOICE_JNI,
    PLUGIN_LITERT,
    PLUGIN_QNN,
    LITERT_RUNTIME,
    LITERT_MTK_COMPILER,
    LITERT_MTK_DISPATCH,
    LITERT_QCOM_COMPILER,
    LITERT_QCOM_DISPATCH,
    QNN_HTP,
    QNN_SYSTEM,
    MTK_NEURON,
    MTK_APUSYS,
    QCOM_CDSP,
    TENSOR_EDGETPU,
    VULKAN_ICD,
    LIBC,
    LIBCXX,
    LIBART,
    LIBBINDER,
    SYSTEM_OTHER,
    APP_OTHER,
    VENDOR_OTHER,
    UNKNOWN,
}

/**
 * Sanitized native stack frame.
 * Privacy invariant: when [lib] == [NativeLib.UNKNOWN], [relPc] and [buildIdPrefix] MUST be null.
 * Absolute PC/SP, registers, memory mappings, function names, and raw file paths are never stored.
 */
internal data class NativeFrameSummary(
    val lib: NativeLib,
    val relPc: Long? = null,
    val buildIdPrefix: Long? = null,
)

internal data class NativeCrashSummary(
    val state: NativeTraceState,
    val match: ExitMatch = ExitMatch.UNATTRIBUTED,
    val signal: Int? = null,
    val sigCode: Int? = null,
    val faultAddrClass: FaultAddrClass = FaultAddrClass.ABSENT,
    val faultOffset: Int? = null,
    val abortHint: AbortHint = AbortHint.NONE,
    val frames: List<NativeFrameSummary> = emptyList(),
)

internal fun isNamedNativeLib(lib: NativeLib): Boolean = when (lib) {
    NativeLib.UNKNOWN,
    NativeLib.APP_OTHER,
    NativeLib.SYSTEM_OTHER,
    NativeLib.VENDOR_OTHER,
    -> false
    else -> true
}

private val QNN_HTP_VERSIONED_RE = Regex("^libqnnhtpv[0-9]+(stub|skel)?\\.so$")
private val MTK_USDK_VERSIONED_RE = Regex("^libneuronusdk_adapter\\.[0-9]+\\.mtk\\.so$")
private val VULKAN_VENDOR_RE = Regex("^vulkan\\.(adreno|mali|arm|powervr|pastel|ranchu|mediatek|qcom)\\.so$")

internal fun classifyNativeLib(rawFileName: String?): NativeLib {
    if (rawFileName.isNullOrBlank()) return NativeLib.UNKNOWN
    if (rawFileName.startsWith("[") || rawFileName.contains("memfd:") || rawFileName.contains("jit-cache")) {
        return NativeLib.UNKNOWN
    }
    val lower = rawFileName.lowercase(Locale.ROOT)
    val base = lower.substringAfterLast('/')
    if (base.endsWith(".so")) {
        val named = when {
            base == "libvoice_engine.so" -> NativeLib.VOICE_ENGINE
            base == "libvoice_jni.so" -> NativeLib.VOICE_JNI
            base == "libvoice_plugin_litert.so" -> NativeLib.PLUGIN_LITERT
            base == "libvoice_plugin_qnn.so" -> NativeLib.PLUGIN_QNN
            base == "liblitert.so" || base == "liblitertclglaccelerator.so" -> NativeLib.LITERT_RUNTIME
            base == "liblitertcompilerplugin_mediatek.so" -> NativeLib.LITERT_MTK_COMPILER
            base == "liblitertdispatch_mediatek.so" -> NativeLib.LITERT_MTK_DISPATCH
            base == "liblitertcompilerplugin_qualcomm.so" -> NativeLib.LITERT_QCOM_COMPILER
            base == "liblitertdispatch_qualcomm.so" -> NativeLib.LITERT_QCOM_DISPATCH
            base == "libqnnhtp.so" ||
                base == "libqnnhtpprepare.so" ||
                base == "libqnnhtpprofilingreader.so" ||
                QNN_HTP_VERSIONED_RE.matches(base) -> NativeLib.QNN_HTP
            base == "libqnnsystem.so" -> NativeLib.QNN_SYSTEM
            base == "libneuron_adapter.so" ||
                base == "libneuron_adapter_mgvi.so" ||
                base == "libneuronusdk_adapter.so" ||
                base == "libneuronusdk_adapter.mtk.so" ||
                MTK_USDK_VERSIONED_RE.matches(base) ||
                base == "libneuron_runtime.so" ||
                base == "libneuron_sys_util.so" -> NativeLib.MTK_NEURON
            base == "libapu.so" ||
                base == "libapusys.so" ||
                base == "libapusys_midware.so" ||
                base == "libapu_mdw.so" -> NativeLib.MTK_APUSYS
            base == "libcdsprpc.so" || base == "libadsprpc.so" || base == "libsdsprpc.so" -> NativeLib.QCOM_CDSP
            base == "libedgetpu.so" ||
                base == "libedgetpu_client.google.so" ||
                base == "libdarwinn_runtime.so" ||
                base == "libgoogle_tensor_tpu.so" -> NativeLib.TENSOR_EDGETPU
            base == "libvulkan.so" || VULKAN_VENDOR_RE.matches(base) -> NativeLib.VULKAN_ICD
            base == "libc.so" -> NativeLib.LIBC
            base == "libc++_shared.so" || base == "libc++.so" -> NativeLib.LIBCXX
            base == "libart.so" ||
                base == "libartbase.so" ||
                base == "libart-compiler.so" ||
                base == "libartpalette.so" -> NativeLib.LIBART
            base == "libbinder.so" || base == "libbinder_ndk.so" -> NativeLib.LIBBINDER
            else -> null
        }
        if (named != null) return named
    }
    return when {
        lower.startsWith("/data/app/") || lower.startsWith("/data/user/") -> NativeLib.APP_OTHER
        lower.startsWith("/vendor/") || lower.startsWith("/odm/") -> NativeLib.VENDOR_OTHER
        lower.startsWith("/system/") || lower.startsWith("/apex/") -> NativeLib.SYSTEM_OTHER
        else -> NativeLib.UNKNOWN
    }
}

internal fun classifyAbortHint(raw: String?): AbortHint {
    if (raw.isNullOrBlank()) return AbortHint.NONE
    val lower = raw.lowercase(Locale.ROOT)
    return when {
        lower.contains("neuronservice") || lower.contains("ineuronservice") || lower.contains("neuropilot") -> AbortHint.NEURON_SERVICE
        lower.contains("apusys") -> AbortHint.APUSYS
        lower.contains("selinux") || lower.contains("permission denied") || lower.contains("ex_security") -> AbortHint.SELINUX_OR_PERM
        lower.contains("fortify") -> AbortHint.SIGABRT_FORTIFY
        lower.contains("terminating with uncaught") || lower.contains("std::terminate") || lower.contains("libc++abi") -> AbortHint.SIGABRT_CXX
        lower.contains("out of memory") || lower.contains("oom") || lower.contains("bad_alloc") -> AbortHint.OOM
        lower.contains("check failed") || lower.contains("assertion") || lower.contains("fatal") -> AbortHint.CHECK_FAIL
        lower.contains("null pointer") || lower.contains("nullptr") -> AbortHint.NULL_DEREF
        lower.contains("art/") || lower.contains("runtime abort") -> AbortHint.SIGABRT_ART
        lower.contains("invalid argument") -> AbortHint.INVALID_ARGUMENT
        lower.contains("unsupported") || lower.contains("not implemented") -> AbortHint.UNSUPPORTED
        else -> AbortHint.OTHER
    }
}

internal fun parseBuildIdPrefix(rawHex: String?): Long? {
    if (rawHex.isNullOrEmpty()) return null
    val cleaned = rawHex.trim()
    if (cleaned.isEmpty() || cleaned.length > 128) return null
    if (!cleaned.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }) return null
    val take = minOf(16, cleaned.length)
    return cleaned.substring(0, take).toULongOrNull(16)?.toLong()
}

/**
 * Pure-Kotlin bounded wire reader for raw Android 12-17 `tombstone.proto` streams.
 *
 * IMPORTANT: Android `ApplicationExitInfo.getTraceInputStream()` for `REASON_CRASH_NATIVE`
 * returns **raw protobuf** (never wrap in `GZIPInputStream`).
 */
internal object TombstoneParser {
    const val DEFAULT_MAX_BYTES = 4 * 1024 * 1024 // 4 MiB
    const val DEFAULT_MAX_FRAMES = 12
    const val DEFAULT_MAX_ABORT_BYTES = 2048 // 2 KiB
    const val DEFAULT_TIMEOUT_MS = 500L

    private const val WIRE_VARINT = 0
    private const val WIRE_64BIT = 1
    private const val WIRE_LENGTH_DELIMITED = 2
    private const val WIRE_32BIT = 5

    // Android Tombstone proto field numbers (system/core/debuggerd/proto/tombstone.proto)
    private const val FIELD_TID = 6
    private const val FIELD_SIGNAL_INFO = 10
    private const val FIELD_ABORT_MESSAGE = 14
    private const val FIELD_THREADS = 16

    // Signal proto
    private const val SIG_NUMBER = 1
    private const val SIG_CODE = 3
    private const val SIG_HAS_FAULT_ADDR = 8
    private const val SIG_FAULT_ADDR = 9

    // Map entry for Tombstone.threads
    private const val MAP_KEY = 1
    private const val MAP_VALUE = 2

    // Thread proto
    private const val THREAD_CURRENT_BACKTRACE = 4

    // BacktraceFrame proto
    private const val FRAME_REL_PC = 1
    private const val FRAME_FILE_NAME = 6
    private const val FRAME_BUILD_ID = 8

    private class BudgetException(val state: NativeTraceState) : RuntimeException()

    private class WireSlice(
        val data: ByteArray,
        var pos: Int,
        val end: Int,
        val deadlineNanos: Long,
    ) {
        private var opCount = 0

        fun remaining(): Int = end - pos

        private fun checkDeadline() {
            if ((++opCount and 0x3F) == 0 && System.nanoTime() > deadlineNanos) {
                throw BudgetException(NativeTraceState.TIMEOUT)
            }
        }

        fun readVarint(): Long {
            checkDeadline()
            var result = 0L
            var shift = 0
            while (shift < 64) {
                if (pos >= end) throw BudgetException(NativeTraceState.INVALID)
                val b = data[pos++].toInt() and 0xFF
                result = result or ((b and 0x7F).toLong() shl shift)
                if ((b and 0x80) == 0) return result
                shift += 7
            }
            throw BudgetException(NativeTraceState.INVALID)
        }

        fun readLength(): Int {
            val len = readVarint()
            if (len < 0 || len > remaining().toLong()) {
                throw BudgetException(NativeTraceState.INVALID)
            }
            return len.toInt()
        }

        fun subSlice(len: Int): WireSlice {
            val nextEnd = pos + len
            if (len < 0 || nextEnd > end) throw BudgetException(NativeTraceState.INVALID)
            val sub = WireSlice(data, pos, nextEnd, deadlineNanos)
            pos = nextEnd
            return sub
        }

        fun skip(wireType: Int) {
            when (wireType) {
                WIRE_VARINT -> readVarint()
                WIRE_64BIT -> {
                    if (remaining() < 8) throw BudgetException(NativeTraceState.INVALID)
                    pos += 8
                }
                WIRE_LENGTH_DELIMITED -> {
                    val len = readLength()
                    pos += len
                }
                WIRE_32BIT -> {
                    if (remaining() < 4) throw BudgetException(NativeTraceState.INVALID)
                    pos += 4
                }
                else -> throw BudgetException(NativeTraceState.INVALID)
            }
        }

        fun readUtf8Bounded(maxBytes: Int): String {
            val len = readLength()
            val start = pos
            pos += len
            val take = minOf(len, maxBytes)
            return String(data, start, take, Charsets.UTF_8)
        }
    }

    private fun readBoundedBytes(
        input: InputStream,
        maxBytes: Int,
        deadlineNanos: Long,
    ): Pair<ByteArray, Boolean> {
        val out = java.io.ByteArrayOutputStream(minOf(maxBytes, 64 * 1024))
        val chunk = ByteArray(16 * 1024)
        var total = 0
        var truncated = false
        while (true) {
            if (Thread.currentThread().isInterrupted || System.nanoTime() > deadlineNanos) {
                throw BudgetException(NativeTraceState.TIMEOUT)
            }
            val room = maxBytes - total
            if (room <= 0) {
                val extra = input.read()
                if (extra != -1) truncated = true
                break
            }
            val n = input.read(chunk, 0, minOf(chunk.size, room))
            if (n < 0) break
            if (n == 0) continue
            out.write(chunk, 0, n)
            total += n
        }
        return out.toByteArray() to truncated
    }

    fun parse(
        input: InputStream,
        match: ExitMatch = ExitMatch.UNATTRIBUTED,
        maxBytes: Int = DEFAULT_MAX_BYTES,
        maxFrames: Int = DEFAULT_MAX_FRAMES,
        timeoutMs: Long = DEFAULT_TIMEOUT_MS,
    ): NativeCrashSummary {
        val deadlineNanos = System.nanoTime() + timeoutMs * 1_000_000L
        return try {
            val (bytes, truncated) = readBoundedBytes(input, maxBytes, deadlineNanos)
            if (bytes.isEmpty()) return NativeCrashSummary(NativeTraceState.NO_TRACE, match = match)
            // Detect accidental gzip header (raw protobuf expected; refuse silently inflating bombs).
            if (bytes.size >= 2 && (bytes[0].toInt() and 0xFF) == 0x1F && (bytes[1].toInt() and 0xFF) == 0x8B) {
                return NativeCrashSummary(NativeTraceState.INVALID, match = match)
            }
            parseBytes(bytes, truncated, match, maxFrames, deadlineNanos)
        } catch (e: BudgetException) {
            NativeCrashSummary(e.state, match = match)
        } catch (_: Throwable) {
            NativeCrashSummary(NativeTraceState.INVALID, match = match)
        }
    }

    fun parseBytes(
        bytes: ByteArray,
        truncated: Boolean = false,
        match: ExitMatch = ExitMatch.UNATTRIBUTED,
        maxFrames: Int = DEFAULT_MAX_FRAMES,
        deadlineNanos: Long = System.nanoTime() + DEFAULT_TIMEOUT_MS * 1_000_000L,
    ): NativeCrashSummary {
        return try {
            val root = WireSlice(bytes, 0, bytes.size, deadlineNanos)
            var tid: Long? = null
            var signal: Int? = null
            var sigCode: Int? = null
            var hasFaultAddr = false
            var faultAddr: Long? = null
            var sawSignalInfo = false
            var abortHint = AbortHint.NONE
            var sawAnyKnownField = false
            // Store thread slices lazily so we match strictly by top-level `tid` regardless of wire order.
            var matchedFrames: List<NativeFrameSummary>? = null
            val candidateThreads = HashMap<Long, Pair<Int, Int>>()

            while (root.remaining() > 0) {
                val tag = try {
                    root.readVarint()
                } catch (e: BudgetException) {
                    if (truncated && sawAnyKnownField) break else throw e
                }
                val fieldNum = (tag ushr 3).toInt()
                val wireType = (tag and 0x07).toInt()
                if (fieldNum <= 0) throw BudgetException(NativeTraceState.INVALID)

                try {
                    when (fieldNum) {
                        FIELD_TID -> {
                            if (wireType != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                            tid = root.readVarint() and 0xFFFFFFFFL
                            sawAnyKnownField = true
                        }
                        FIELD_SIGNAL_INFO -> {
                            if (wireType != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                            val sub = root.subSlice(root.readLength())
                            val parsed = parseSignal(sub)
                            sawSignalInfo = true
                            signal = parsed.signal
                            sigCode = parsed.code
                            hasFaultAddr = parsed.hasFaultAddr
                            faultAddr = parsed.faultAddr
                            sawAnyKnownField = true
                        }
                        FIELD_ABORT_MESSAGE -> {
                            if (wireType != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                            abortHint = classifyAbortHint(root.readUtf8Bounded(DEFAULT_MAX_ABORT_BYTES))
                            sawAnyKnownField = true
                        }
                        FIELD_THREADS -> {
                            if (wireType != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                            val entryLen = root.readLength()
                            val entry = root.subSlice(entryLen)
                            val (key, threadRange) = parseThreadMapEntry(entry)
                            if (key != null && threadRange != null) {
                                sawAnyKnownField = true
                                if (tid != null && key == tid) {
                                    matchedFrames = parseThreadFrames(
                                        WireSlice(bytes, threadRange.first, threadRange.second, deadlineNanos),
                                        maxFrames,
                                    )
                                } else if (matchedFrames == null && candidateThreads.size < 256) {
                                    candidateThreads[key] = threadRange
                                }
                            }
                        }
                        else -> root.skip(wireType)
                    }
                } catch (e: BudgetException) {
                    if (truncated && sawAnyKnownField) break else throw e
                }
            }

            if (matchedFrames == null && tid != null) {
                val range = candidateThreads[tid]
                if (range != null) {
                    matchedFrames = runCatching {
                        parseThreadFrames(
                            WireSlice(bytes, range.first, range.second, deadlineNanos),
                            maxFrames,
                        )
                    }.getOrNull()
                }
            }

            if (!sawAnyKnownField) {
                return NativeCrashSummary(
                    if (truncated) NativeTraceState.TRUNCATED else NativeTraceState.INVALID,
                    match = match,
                )
            }

            // proto3 omits default zero values on the wire:
            // - if `signal_info` is present and `code` (field 3) is omitted, `si_code` is 0 (SI_USER).
            // - if `has_fault_address == true` and `fault_address` (field 9) is omitted, address is 0 (NULL).
            val effectiveSigCode = if (sawSignalInfo) (sigCode ?: 0) else null
            val addrClass: FaultAddrClass
            val faultOffset: Int?
            if (!hasFaultAddr) {
                addrClass = FaultAddrClass.ABSENT
                faultOffset = null
            } else {
                val raw = faultAddr ?: 0L
                if (raw == 0L) {
                    addrClass = FaultAddrClass.NULL
                    faultOffset = 0
                } else if (raw in 1L..4095L) {
                    addrClass = FaultAddrClass.NEAR_NULL
                    faultOffset = raw.toInt()
                } else {
                    addrClass = FaultAddrClass.OTHER
                    faultOffset = null
                }
            }

            NativeCrashSummary(
                state = if (truncated) NativeTraceState.TRUNCATED else NativeTraceState.AVAILABLE,
                match = match,
                signal = signal,
                sigCode = effectiveSigCode,
                faultAddrClass = addrClass,
                faultOffset = faultOffset,
                abortHint = abortHint,
                frames = matchedFrames.orEmpty(),
            )
        } catch (e: BudgetException) {
            NativeCrashSummary(e.state, match = match)
        } catch (_: Throwable) {
            NativeCrashSummary(NativeTraceState.INVALID, match = match)
        }
    }

    private data class ParsedSignal(
        val signal: Int?,
        val code: Int?,
        val hasFaultAddr: Boolean,
        val faultAddr: Long?,
    )

    private fun parseSignal(slice: WireSlice): ParsedSignal {
        var signal: Int? = null
        var code: Int? = null
        var hasFaultAddr = false
        var faultAddr: Long? = null
        while (slice.remaining() > 0) {
            val tag = slice.readVarint()
            val field = (tag ushr 3).toInt()
            val wire = (tag and 0x07).toInt()
            when (field) {
                SIG_NUMBER -> {
                    if (wire != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                    signal = slice.readVarint().toInt()
                }
                SIG_CODE -> {
                    if (wire != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                    // Preserve signed int32 semantics (e.g. SI_TKILL = -6, SI_USER = 0, SEGV_MAPERR = 1).
                    code = slice.readVarint().toInt()
                }
                SIG_HAS_FAULT_ADDR -> {
                    if (wire != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                    hasFaultAddr = slice.readVarint() != 0L
                }
                SIG_FAULT_ADDR -> {
                    if (wire != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                    faultAddr = slice.readVarint()
                }
                else -> slice.skip(wire)
            }
        }
        return ParsedSignal(signal, code, hasFaultAddr, faultAddr)
    }

    private fun parseThreadMapEntry(entry: WireSlice): Pair<Long?, Pair<Int, Int>?> {
        var key: Long? = null
        var range: Pair<Int, Int>? = null
        while (entry.remaining() > 0) {
            val tag = entry.readVarint()
            val field = (tag ushr 3).toInt()
            val wire = (tag and 0x07).toInt()
            when (field) {
                MAP_KEY -> {
                    if (wire != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                    key = entry.readVarint() and 0xFFFFFFFFL
                }
                MAP_VALUE -> {
                    if (wire != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                    val len = entry.readLength()
                    range = entry.pos to (entry.pos + len)
                    entry.pos += len
                }
                else -> entry.skip(wire)
            }
        }
        return key to range
    }

    private fun parseThreadFrames(thread: WireSlice, maxFrames: Int): List<NativeFrameSummary> {
        val frames = ArrayList<NativeFrameSummary>(minOf(maxFrames, 12))
        while (thread.remaining() > 0 && frames.size < maxFrames) {
            val tag = thread.readVarint()
            val field = (tag ushr 3).toInt()
            val wire = (tag and 0x07).toInt()
            when (field) {
                THREAD_CURRENT_BACKTRACE -> {
                    if (wire != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                    val frameSlice = thread.subSlice(thread.readLength())
                    frames.add(parseFrame(frameSlice))
                }
                else -> thread.skip(wire)
            }
        }
        return frames
    }

    private fun parseFrame(frame: WireSlice): NativeFrameSummary {
        var relPc: Long? = null
        var lib = NativeLib.UNKNOWN
        var buildIdPrefix: Long? = null
        while (frame.remaining() > 0) {
            val tag = frame.readVarint()
            val field = (tag ushr 3).toInt()
            val wire = (tag and 0x07).toInt()
            when (field) {
                FRAME_REL_PC -> {
                    if (wire != WIRE_VARINT) throw BudgetException(NativeTraceState.INVALID)
                    relPc = frame.readVarint()
                }
                FRAME_FILE_NAME -> {
                    if (wire != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                    lib = classifyNativeLib(frame.readUtf8Bounded(256))
                }
                FRAME_BUILD_ID -> {
                    if (wire != WIRE_LENGTH_DELIMITED) throw BudgetException(NativeTraceState.INVALID)
                    buildIdPrefix = parseBuildIdPrefix(frame.readUtf8Bounded(128))
                }
                else -> frame.skip(wire)
            }
        }
        // Double privacy guard: only explicitly named libraries may expose relPc or buildId.
        // UNKNOWN, APP_OTHER, SYSTEM_OTHER, and VENDOR_OTHER are strictly redacted.
        return if (!isNamedNativeLib(lib)) {
            NativeFrameSummary(lib, null, null)
        } else {
            NativeFrameSummary(lib, relPc, buildIdPrefix)
        }
    }
}
