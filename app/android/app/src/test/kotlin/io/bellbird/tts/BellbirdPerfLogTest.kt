package io.bellbird.tts

import io.bellbird.tts.diagnostics.BellbirdPerfLog
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.EngineFacts
import io.bellbird.tts.diagnostics.EnvironmentFacts
import io.bellbird.tts.diagnostics.Exit
import io.bellbird.tts.diagnostics.HardwareTelemetry
import io.bellbird.tts.diagnostics.PublicSelfCheck
import io.bellbird.tts.diagnostics.Target
import io.bellbird.tts.diagnostics.diagnosticSnapshot
import io.bellbird.tts.music.parseNumericSegId
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BellbirdPerfLogTest {
    @After
    fun tearDown() {
        BellbirdPerfLog.resetForTests()
        Diagnostics.lastPerfTrace = null
    }

    @Test
    fun disabledSkipsFormattingAndEmission() {
        BellbirdPerfLog.nativeLoadedProvider = { false }
        BellbirdPerfLog.nativeEnabledProvider = { false }
        BellbirdPerfLog.loggableDebugProvider = { false }
        var made = false
        var fallbackCalls = 0
        BellbirdPerfLog.fallbackLogger = { fallbackCalls++ }
        BellbirdPerfLog.emit {
            made = true
            "ev=span t_ms=1 dur_us=2 cat=cpu name=test backend=cpu"
        }
        assertFalse(made)
        assertEquals(0, fallbackCalls)
    }

    @Test
    fun nativeLoadedEmitsOnceAndDoesNotBypassNativeRejection() {
        val nativeLines = mutableListOf<String>()
        var fallbackCalls = 0
        BellbirdPerfLog.clockMs = { 4242L }
        BellbirdPerfLog.nativeLoadedProvider = { true }
        BellbirdPerfLog.nativeEnabledProvider = { true }
        BellbirdPerfLog.loggableDebugProvider = { true }
        BellbirdPerfLog.nativeEmitter = { line ->
            nativeLines += line
            false // simulate native rejection or acceptance
        }
        BellbirdPerfLog.fallbackLogger = { fallbackCalls++ }

        BellbirdPerfLog.emit { "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=start role=fg gap_ms=-1 buf_ms=100" }

        assertEquals(
            listOf("ev=play_state t_ms=4242 state=start role=fg gap_ms=-1 buf_ms=100"),
            nativeLines,
        )
        assertEquals(0, fallbackCalls)
    }

    @Test
    fun fallbackUsedOnlyWhenNativeNotLoadedAndDebugLoggable() {
        val fallbackLines = mutableListOf<String>()
        BellbirdPerfLog.nativeLoadedProvider = { false }
        BellbirdPerfLog.nativeEnabledProvider = { false }
        BellbirdPerfLog.loggableDebugProvider = { true }
        BellbirdPerfLog.fallbackLogger = { fallbackLines += it }

        BellbirdPerfLog.emit { "ev=tts_req t_ms=1000 chars=42 rate=1.0 open_us=100 read1_us=200 accepted1_us=300 callback_us=50 max_callback_us=20 bytes=9600 total_us=5000 outcome=done" }

        assertEquals(1, fallbackLines.size)
        assertTrue(fallbackLines[0].startsWith("ev=tts_req t_ms=1000 "))
    }

    @Test
    fun formatHwSampleLineOmitsNullAndNonFiniteFields() {
        val full = BellbirdPerfLog.formatHwSampleLine(
            1234L,
            HardwareTelemetry(
                currentUa = -850000,
                voltageMv = 3950,
                batteryTempC = 31.2,
                charging = false,
                thermalStatus = 0,
                thermalHeadroom = 0.45f,
            ),
        )
        assertEquals(
            "ev=hw_sample t_ms=1234 i_ua=-850000 v_mv=3950 bat_c=31.2 chg=0 therm_os=0 therm_hr=0.45",
            full,
        )
        val sparse = BellbirdPerfLog.formatHwSampleLine(
            99L,
            HardwareTelemetry(
                batteryTempC = Double.NaN,
                thermalHeadroom = Float.NaN,
            ),
        )
        assertEquals("ev=hw_sample t_ms=99", sparse)
    }

    @Test
    fun diagnosticSnapshotIncludesOptionalHardwareAndPerfTrace() {
        val env = EnvironmentFacts(
            coreCode = 20,
            sdk = 35,
            processBits = 64,
            pageBytes = 16384L,
            target = Target.V79,
            cdspVisible = true,
            previousExit = Exit.UNKNOWN,
            htpActive = true,
            batch4 = true,
            defaultAnchor = true,
            adpfHeadroom = 0.72,
            batteryTempC = 33.5,
            batteryCurrentUa = -920000,
            batteryVoltageMv = 3980,
            batteryCharging = false,
        )
        val trace = "ev=hw_sample t_ms=10 i_ua=-920000 v_mv=3980 bat_c=33.5 chg=0 therm_os=0 therm_hr=0.72\n" +
            "ev=qnn_open t_ms=12 sg=voxcpm2.locdit.b1 target=qnn:v79 init_perf=1 htp_shared=ok rpc_lat_ok=1 share_ctx=1 vtcm_mb=0 open_ms=42.50"
        val snap = diagnosticSnapshot(env, EngineFacts(), emptyList(), perfTrace = trace)
        assertTrue(snap.report.contains("adpf_headroom=0.72"))
        assertTrue(snap.report.contains("battery_c=33.5 battery_ua=-920000 battery_mv=3980 battery_chg=false"))
        assertTrue(snap.report.contains("[PERF_TRACE]\n$trace\n```"))

        val clean = diagnosticSnapshot(
            env.copy(
                adpfHeadroom = null,
                batteryTempC = null,
                batteryCurrentUa = null,
                batteryVoltageMv = null,
                batteryCharging = null,
            ),
            EngineFacts(),
            emptyList(),
            perfTrace = "   ",
        )
        assertFalse(clean.report.contains("adpf_headroom="))
        assertFalse(clean.report.contains("battery_c="))
        assertFalse(clean.report.contains("[PERF_TRACE]"))
    }

    @Test
    fun parseNumericSegIdHandlesPrefixedAndRawIds() {
        assertEquals(0L, parseNumericSegId("seg_0"))
        assertEquals(12L, parseNumericSegId("seg_12"))
        assertEquals(42L, parseNumericSegId("42"))
        assertNull(parseNumericSegId("seg_abc"))
        assertNull(parseNumericSegId("not_a_number"))
        assertNull(parseNumericSegId(""))
    }

    @Test
    fun thermalHeadroomPollsAtMostOncePerTenSeconds() {
        var polls = 0
        var nextValue: Float? = 0.42f
        val fetch = {
            polls++
            nextValue
        }
        assertEquals(0.42f, BellbirdPerfLog.pollThermalHeadroomRateLimited(1_000L, fetch))
        assertEquals(1, polls)
        // Intermediate 500ms ticks return cached finite value without polling OS API.
        assertEquals(0.42f, BellbirdPerfLog.pollThermalHeadroomRateLimited(1_500L, fetch))
        assertEquals(0.42f, BellbirdPerfLog.pollThermalHeadroomRateLimited(10_999L, fetch))
        assertEquals(1, polls)
        // At >= 10s elapsed, polls again and updates cache.
        nextValue = 0.78f
        assertEquals(0.78f, BellbirdPerfLog.pollThermalHeadroomRateLimited(11_000L, fetch))
        assertEquals(2, polls)
        // Non-finite OS response clears cached value on poll and still rate-limits.
        nextValue = Float.NaN
        assertNull(BellbirdPerfLog.pollThermalHeadroomRateLimited(21_000L, fetch))
        assertEquals(3, polls)
        assertNull(BellbirdPerfLog.pollThermalHeadroomRateLimited(21_500L, fetch))
        assertEquals(3, polls)
    }

    @Test
    fun withPerfCaptureClearsStaleTraceAndDrainsOnEarlyReturnAndException() {
        val events = mutableListOf<String>()
        var drainedTrace: String? = "ev=qnn_open t_ms=1 sg=a target=qnn:v79 init_perf=1 htp_shared=ok rpc_lat_ok=1 share_ctx=1 vtcm_mb=0 open_ms=1.00"
        BellbirdPerfLog.captureSetter = { on -> events += "cap=$on" }
        BellbirdPerfLog.traceDrainer = {
            events += "drain"
            drainedTrace
        }
        Diagnostics.lastPerfTrace = "STALE_TRACE"

        val result = PublicSelfCheck.withPerfCapture(context = null, sampleHardware = false) {
            events += "body"
            assertNull(Diagnostics.lastPerfTrace)
            null
        }
        assertNull(result)
        assertEquals(listOf("cap=true", "body", "cap=false", "drain"), events)
        assertEquals(drainedTrace, Diagnostics.lastPerfTrace)

        events.clear()
        drainedTrace = "   "
        var threw = false
        try {
            PublicSelfCheck.withPerfCapture(context = null, sampleHardware = false) {
                events += "throw"
                throw IllegalStateException("boom")
            }
        } catch (_: IllegalStateException) {
            threw = true
        }
        assertTrue(threw)
        assertEquals(listOf("cap=true", "throw", "cap=false", "drain"), events)
        assertNull(Diagnostics.lastPerfTrace)
    }
}
