package io.bellbird.tts.music

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-JVM optical decoder for Bellbird `Punch Matrix v1` speaker-grille posters.
 *
 * Accepts raw ARGB [IntArray] pixels with zero `android.*` dependencies so it can be
 * thoroughly tested on the JVM against JPEG-compressed, scaled, rotated, and cropped
 * full-chassis renders across all 5 Morandi palettes and all 3 density tiers.
 */
object BraunPunchOpticalDecoder {
    data class Point(val x: Double, val y: Double)

    data class DecodeResult(
        val payload: PunchPayload,
        val tier: PunchTier,
        val corners: List<Point>,
        val rotationDeg: Int,
        val isLightBody: Boolean,
    )

    private data class CandidateRivet(
        val x: Double,
        val y: Double,
        val radius: Double,
        val score: Double,
        val outerLuma: Double,
        val ringLuma: Double,
        val capLuma: Double,
        val centerLuma: Double,
    )

    private data class CandidateQuad(
        val corners: Array<CandidateRivet>, // ordered clockwise
        val score: Double,
    )

    // Precomputed unit vectors at 12 angles around the circle for fast concentric ring checks.
    private val ringCos = DoubleArray(12) { cos(it * Math.PI / 6.0) }
    private val ringSin = DoubleArray(12) { sin(it * Math.PI / 6.0) }

    // Precomputed unit vectors at 8 angles for fine refinement.
    private val fineCos = DoubleArray(8) { cos(it * Math.PI / 4.0) }
    private val fineSin = DoubleArray(8) { sin(it * Math.PI / 4.0) }

    /**
     * Attempts to locate the 4 CNC corner rivets of the perforated speaker grille,
     * rectify perspective/rotation, sample `T0`/`T1`/`T2`, and RS+CRC decode the payload.
     */
    fun decode(pixels: IntArray, width: Int, height: Int): DecodeResult? {
        if (width < 64 || height < 64 || pixels.size < width * height) return null

        val maxDim = max(width, height)
        val scale = if (maxDim > 960) 960.0 / maxDim else 1.0
        val w = max(64, (width * scale).roundToInt())
        val h = max(64, (height * scale).roundToInt())
        val invScale = width.toDouble() / w.toDouble()
        val invScaleY = height.toDouble() / h.toDouble()

        val luma = buildDownscaledLuma(pixels, width, height, w, h)
        val candidates = detectRivetCandidates(luma, w, h)
        if (candidates.size < 4) return null

        val quads = assembleQuads(candidates, luma, w, h)
        for (quad in quads.take(10)) {
            val fullCorners = Array(4) { i ->
                val c = quad.corners[i]
                val estX = c.x * invScale
                val estY = c.y * invScaleY
                val estR = c.radius * ((invScale + invScaleY) * 0.5)
                refineRivetCenter(pixels, width, height, estX, estY, estR)
            }
            val result = tryDecodeQuad(pixels, width, height, fullCorners)
            if (result != null) return result
        }
        return null
    }

    private fun buildDownscaledLuma(
        pixels: IntArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int,
    ): FloatArray {
        val out = FloatArray(dstW * dstH)
        if (srcW == dstW && srcH == dstH) {
            for (i in 0 until dstW * dstH) {
                val c = pixels[i]
                val r = (c ushr 16) and 0xFF
                val g = (c ushr 8) and 0xFF
                val b = c and 0xFF
                out[i] = (0.299f * r + 0.587f * g + 0.114f * b)
            }
            return out
        }
        val sx = srcW.toDouble() / dstW
        val sy = srcH.toDouble() / dstH
        for (y in 0 until dstH) {
            val fy0 = (y * sy).toInt().coerceIn(0, srcH - 1)
            val fy1 = (((y + 1) * sy).toInt() - 1).coerceIn(fy0, srcH - 1)
            for (x in 0 until dstW) {
                val fx0 = (x * sx).toInt().coerceIn(0, srcW - 1)
                val fx1 = (((x + 1) * sx).toInt() - 1).coerceIn(fx0, srcW - 1)
                var sum = 0f
                var cnt = 0
                var py = fy0
                while (py <= fy1) {
                    val rowOff = py * srcW
                    var px = fx0
                    while (px <= fx1) {
                        val c = pixels[rowOff + px]
                        val r = (c ushr 16) and 0xFF
                        val g = (c ushr 8) and 0xFF
                        val b = c and 0xFF
                        sum += (0.299f * r + 0.587f * g + 0.114f * b)
                        cnt++
                        px++
                    }
                    py++
                }
                out[y * dstW + x] = sum / max(1, cnt)
            }
        }
        return out
    }

    private fun sampleLumaBilinear(luma: FloatArray, w: Int, h: Int, x: Double, y: Double): Double {
        val cx = x.coerceIn(0.0, (w - 1).toDouble())
        val cy = y.coerceIn(0.0, (h - 1).toDouble())
        val x0 = cx.toInt()
        val y0 = cy.toInt()
        val x1 = min(w - 1, x0 + 1)
        val y1 = min(h - 1, y0 + 1)
        val dx = cx - x0
        val dy = cy - y0
        val top = luma[y0 * w + x0] * (1.0 - dx) + luma[y0 * w + x1] * dx
        val bot = luma[y1 * w + x0] * (1.0 - dx) + luma[y1 * w + x1] * dx
        return top * (1.0 - dy) + bot * dy
    }

    private fun pixelLuma(argb: Int): Double {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return 0.299 * r + 0.587 * g + 0.114 * b
    }

    private fun pixelChroma(argb: Int): Double {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return (max(r, max(g, b)) - min(r, min(g, b))).toDouble()
    }

    private fun sampleArgbLumaBilinear(pixels: IntArray, w: Int, h: Int, x: Double, y: Double): Double {
        val cx = x.coerceIn(0.0, (w - 1).toDouble())
        val cy = y.coerceIn(0.0, (h - 1).toDouble())
        val x0 = cx.toInt()
        val y0 = cy.toInt()
        val x1 = min(w - 1, x0 + 1)
        val y1 = min(h - 1, y0 + 1)
        val dx = cx - x0
        val dy = cy - y0
        val top = pixelLuma(pixels[y0 * w + x0]) * (1.0 - dx) + pixelLuma(pixels[y0 * w + x1]) * dx
        val bot = pixelLuma(pixels[y1 * w + x0]) * (1.0 - dx) + pixelLuma(pixels[y1 * w + x1]) * dx
        return top * (1.0 - dy) + bot * dy
    }

    private fun detectRivetCandidates(luma: FloatArray, w: Int, h: Int): List<CandidateRivet> {
        val minDim = min(w, h).toDouble()
        // Rivet outer radius covers ~2%..9% of the shorter image dimension across T0/T1/T2 & crops.
        val minR = max(4.5, minDim * 0.015)
        val maxR = min(46.0, minDim * 0.095)
        val radii = mutableListOf<Double>()
        var r = minR
        while (r <= maxR) {
            radii.add(r)
            r *= 1.12
        }

        val raw = mutableListOf<CandidateRivet>()
        for (rad in radii) {
            val stride = max(2, (rad * 0.16).roundToInt())
            val margin = (rad * 1.15).toInt() + 1
            if (margin >= w / 2 || margin >= h / 2) continue
            val rRing = rad * 0.75
            val rCap = rad * 0.45
            val rOuter = rad * 1.12
            var y = margin
            while (y < h - margin) {
                var x = margin
                while (x < w - margin) {
                    val scored = scoreRivetAt(luma, w, h, x.toDouble(), y.toDouble(), rad, rRing, rCap, rOuter)
                    if (scored != null) {
                        raw.add(scored)
                    }
                    x += stride
                }
                y += stride
            }
        }

        // Non-maximum suppression: keep the strongest concentric hit inside each neighborhood,
        // with per-scale quota so small data-dot clusters never starve real corner rivets.
        raw.sortByDescending { it.score }
        val kept = mutableListOf<CandidateRivet>()
        val perRadiusCount = HashMap<Int, Int>()
        for (cand in raw) {
            val bucket = (cand.radius / 2.5).roundToInt()
            if ((perRadiusCount[bucket] ?: 0) >= 20) continue
            val suppressed = kept.any { k ->
                hypot(cand.x - k.x, cand.y - k.y) < max(cand.radius, k.radius) * 1.25
            }
            if (!suppressed) {
                kept.add(cand)
                perRadiusCount[bucket] = (perRadiusCount[bucket] ?: 0) + 1
                if (kept.size >= 80) break
            }
        }
        return kept
    }

    private fun scoreRivetAt(
        luma: FloatArray,
        w: Int,
        h: Int,
        cx: Double,
        cy: Double,
        rad: Double,
        rRing: Double,
        rCap: Double,
        rOuter: Double,
    ): CandidateRivet? {
        val centerL = sampleLumaBilinear(luma, w, h, cx, cy)
        val ringSamples = DoubleArray(12)
        val capSamples = DoubleArray(12)
        var ringSum = 0.0
        var capSum = 0.0
        var outerSum = 0.0

        for (i in 0 until 12) {
            val vx = ringCos[i]
            val vy = ringSin[i]
            val rl = sampleLumaBilinear(luma, w, h, cx + vx * rRing, cy + vy * rRing)
            ringSamples[i] = rl
            ringSum += rl

            val cl = sampleLumaBilinear(luma, w, h, cx + vx * rCap, cy + vy * rCap)
            capSamples[i] = cl
            capSum += cl

            outerSum += sampleLumaBilinear(luma, w, h, cx + vx * rOuter, cy + vy * rOuter)
        }

        ringSamples.sort()
        capSamples.sort()
        val ringMean = ringSum / 12.0
        val capMean = capSum / 12.0
        val outerMean = outerSum / 12.0
        // Drop the 2 most extreme samples on each ring so 1 px stride phase or JPEG
        // 8×8 ringing on a narrow 540w countersink groove never rejects a real 360° CNC rivet.
        val ringSpread = ringSamples[9] - ringSamples[2]
        val capSpread = capSamples[9] - capSamples[2]

        // Shared CNC bullseye invariant across ALL 5 Morandi palettes (light & dark):
        // 1. Dark recessed countersink ring (low luma, smooth all 360° around)
        // 2. Brighter uniform matte anodized cap inside the ring
        // 3. Center recess (dark hex or bright Leica accent dot) distinctly separated from the cap
        val capMinusRing = capMean - ringMean
        if (capMinusRing < 55.0) return null
        if (ringMean > 112.0) return null
        if (ringSpread > max(78.0, capMinusRing * 0.76)) return null
        if (capSpread > max(78.0, capMinusRing * 0.76)) return null

        // Center can be a dark hex socket (lower luma than cap) or a bright Leica matte accent dot (higher luma than cap on dark chassis).
        val capMinusCenter = abs(capMean - centerL)
        if (capMinusCenter < 20.0) return null

        val ringUniformity = 1.0 - (ringSpread / 150.0).coerceIn(0.0, 0.74)
        val capUniformity = 1.0 - (capSpread / 150.0).coerceIn(0.0, 0.74)
        val centerBonus = (capMinusCenter / 120.0).coerceIn(0.3, 1.2)
        val score = capMinusRing * ringUniformity * capUniformity * (0.7 + 0.3 * centerBonus)
        if (score < 30.0) return null

        return CandidateRivet(
            x = cx,
            y = cy,
            radius = rad,
            score = score,
            outerLuma = outerMean,
            ringLuma = ringMean,
            capLuma = capMean,
            centerLuma = centerL,
        )
    }

    private fun assembleQuads(
        candidates: List<CandidateRivet>,
        luma: FloatArray,
        w: Int,
        h: Int,
    ): List<CandidateQuad> {
        val quads = mutableListOf<CandidateQuad>()
        val seedCount = min(candidates.size, 48)
        for (i in 0 until seedCount) {
            val a = candidates[i]
            // Match only radius-compatible peers so swarms of small data-dot hits
            // can never crowd out a genuine corner rivet of a different scale.
            val peers = mutableListOf<CandidateRivet>()
            for (p in i + 1 until candidates.size) {
                val cand = candidates[p]
                if (radiusCompatible(a.radius, cand.radius)) {
                    peers.add(cand)
                    if (peers.size >= 16) break
                }
            }
            val pn = peers.size
            for (j in 0 until pn) {
                val b = peers[j]
                for (k in j + 1 until pn) {
                    val c = peers[k]
                    for (m in k + 1 until pn) {
                        val d = peers[m]
                        val ordered = orderClockwise(arrayOf(a, b, c, d))
                        val quadScore = evaluateQuad(ordered, luma, w, h) ?: continue
                        quads.add(CandidateQuad(ordered, quadScore))
                    }
                }
            }
        }
        quads.sortByDescending { it.score }
        // Deduplicate near-identical quads.
        val unique = mutableListOf<CandidateQuad>()
        for (q in quads) {
            val qcx = q.corners.sumOf { it.x } / 4.0
            val qcy = q.corners.sumOf { it.y } / 4.0
            val dup = unique.any { u ->
                val ucx = u.corners.sumOf { it.x } / 4.0
                val ucy = u.corners.sumOf { it.y } / 4.0
                hypot(qcx - ucx, qcy - ucy) < 12.0
            }
            if (!dup) {
                unique.add(q)
                if (unique.size >= 16) break
            }
        }
        return unique
    }

    private fun radiusCompatible(r1: Double, r2: Double): Boolean {
        val hi = max(r1, r2)
        val lo = min(r1, r2)
        return lo > 0 && hi / lo <= 1.85
    }

    private fun orderClockwise(pts: Array<CandidateRivet>): Array<CandidateRivet> {
        val cx = pts.sumOf { it.x } / 4.0
        val cy = pts.sumOf { it.y } / 4.0
        return pts.sortedBy { kotlin.math.atan2(it.y - cy, it.x - cx) }.toTypedArray()
    }

    private fun evaluateQuad(
        q: Array<CandidateRivet>,
        luma: FloatArray,
        w: Int,
        h: Int,
    ): Double? {
        val s0 = hypot(q[1].x - q[0].x, q[1].y - q[0].y)
        val s1 = hypot(q[2].x - q[1].x, q[2].y - q[1].y)
        val s2 = hypot(q[3].x - q[2].x, q[3].y - q[2].y)
        val s3 = hypot(q[0].x - q[3].x, q[0].y - q[3].y)
        if (minOf(s0, s1, s2, s3) < 28.0) return null

        // Opposite edges must be roughly equal length (allow perspective distortion).
        if (max(s0, s2) / min(s0, s2) > 1.32) return null
        if (max(s1, s3) / min(s1, s3) > 1.32) return null

        // Verify all 4 corners are near-right angles (allow up to ~20° perspective skew).
        for (i in 0 until 4) {
            val prev = q[(i + 3) % 4]
            val curr = q[i]
            val next = q[(i + 1) % 4]
            val ux = prev.x - curr.x
            val uy = prev.y - curr.y
            val vx = next.x - curr.x
            val vy = next.y - curr.y
            val lu = hypot(ux, uy)
            val lv = hypot(vx, vy)
            if (lu < 1.0 || lv < 1.0) return null
            val cosAngle = (ux * vx + uy * vy) / (lu * lv)
            if (abs(cosAngle) > 0.34) return null
        }

        val edgeA = (s0 + s2) * 0.5
        val edgeB = (s1 + s3) * 0.5
        val longSide = max(edgeA, edgeB)
        val shortSide = min(edgeA, edgeB)
        val aspect = longSide / shortSide
        // Expected anchor-center aspect ratios: T0=2.524, T1=2.429, T2=2.371.
        if (aspect < 1.85 || aspect > 3.10) return null
        val bestAspectErr = minOf(abs(aspect - 2.524), abs(aspect - 2.429), abs(aspect - 2.371))
        val aspectBonus = (1.0 - bestAspectErr / 0.8).coerceIn(0.35, 1.0)

        // Ensure anchor radius matches plausible tier cell pitch inside the quad.
        val avgR = q.sumOf { it.radius } / 4.0
        val expectedRMin = shortSide * 0.045
        val expectedRMax = shortSide * 0.14
        if (avgR < expectedRMin || avgR > expectedRMax) return null

        // Measure interior contrast variance to confirm this is the perforated grille, not a blank bezel.
        val interiorVar = sampleInteriorStd(q, luma, w, h)
        if (interiorVar < 14.0) return null

        val cornerSum = q.sumOf { it.score }
        val capSpread = q.maxOf { it.capLuma } - q.minOf { it.capLuma }
        val consistency = (1.0 - capSpread / 180.0).coerceIn(0.45, 1.0)
        return cornerSum * aspectBonus * consistency * (0.6 + (interiorVar / 90.0).coerceIn(0.0, 0.8))
    }

    private fun sampleInteriorStd(
        q: Array<CandidateRivet>,
        luma: FloatArray,
        w: Int,
        h: Int,
    ): Double {
        var sum = 0.0
        var sumSq = 0.0
        var n = 0
        for (vi in 1..4) {
            val v = vi / 5.0
            for (ui in 1..9) {
                val u = ui / 10.0
                val topX = q[0].x * (1 - u) + q[1].x * u
                val topY = q[0].y * (1 - u) + q[1].y * u
                val botX = q[3].x * (1 - u) + q[2].x * u
                val botY = q[3].y * (1 - u) + q[2].y * u
                val px = topX * (1 - v) + botX * v
                val py = topY * (1 - v) + botY * v
                val l = sampleLumaBilinear(luma, w, h, px, py)
                sum += l
                sumSq += l * l
                n++
            }
        }
        if (n == 0) return 0.0
        val mean = sum / n
        return sqrt(max(0.0, sumSq / n - mean * mean))
    }

    private fun refineRivetCenter(
        pixels: IntArray,
        width: Int,
        height: Int,
        estX: Double,
        estY: Double,
        estR: Double,
    ): Point {
        // Two-pass local concentric-ring refinement (coarse ±0.35R, then fine ±1.5px).
        var bestX = estX
        var bestY = estY
        var bestScore = -1e9
        val rRing = estR * 0.75
        val rCap = estR * 0.45

        fun eval(cx: Double, cy: Double): Double {
            var ringSum = 0.0
            var ringMin = 255.0
            var ringMax = 0.0
            var capSum = 0.0
            for (i in 0 until 8) {
                val vx = fineCos[i]
                val vy = fineSin[i]
                val rl = sampleArgbLumaBilinear(pixels, width, height, cx + vx * rRing, cy + vy * rRing)
                val cl = sampleArgbLumaBilinear(pixels, width, height, cx + vx * rCap, cy + vy * rCap)
                ringSum += rl
                if (rl < ringMin) ringMin = rl
                if (rl > ringMax) ringMax = rl
                capSum += cl
            }
            val rMean = ringSum / 8.0
            val cMean = capSum / 8.0
            return (cMean - rMean) - (ringMax - ringMin) * 0.55
        }

        val search = max(3, (estR * 0.30).roundToInt())
        val step = max(1, search / 4)
        var dy = -search
        while (dy <= search) {
            var dx = -search
            while (dx <= search) {
                val sc = eval(estX + dx, estY + dy)
                if (sc > bestScore) {
                    bestScore = sc
                    bestX = estX + dx
                    bestY = estY + dy
                }
                dx += step
            }
            dy += step
        }

        val fineBaseX = bestX
        val fineBaseY = bestY
        for (fdy in -4..4) {
            for (fdx in -4..4) {
                val cx = fineBaseX + fdx * 0.5
                val cy = fineBaseY + fdy * 0.5
                val sc = eval(cx, cy)
                if (sc > bestScore) {
                    bestScore = sc
                    bestX = cx
                    bestY = cy
                }
            }
        }
        return Point(bestX, bestY)
    }

    private fun tryDecodeQuad(
        pixels: IntArray,
        width: Int,
        height: Int,
        cwCorners: Array<Point>,
    ): DecodeResult? {
        // Compute centroid-to-corner radius for center accent chroma check.
        val edge0 = hypot(cwCorners[1].x - cwCorners[0].x, cwCorners[1].y - cwCorners[0].y)
        val edge1 = hypot(cwCorners[2].x - cwCorners[1].x, cwCorners[2].y - cwCorners[1].y)
        val shortEdge = min(edge0, edge1)

        // Two long-edge orientations exist for any rectangle (0° vs 180°, or 90° vs 270°).
        // Identify which edge pair is long, then prioritize the candidate BR corner by center chroma.
        val longIs01 = edge0 >= edge1
        val baseOrientations = if (longIs01) {
            listOf(
                // Normal: TL=0, TR=1, BR=2, BL=3
                Orientation(arrayOf(cwCorners[0], cwCorners[1], cwCorners[2], cwCorners[3]), 0),
                // Rotated 180°: TL=2, TR=3, BR=0, BL=1
                Orientation(arrayOf(cwCorners[2], cwCorners[3], cwCorners[0], cwCorners[1]), 180),
            )
        } else {
            listOf(
                // Rotated 90° CW in image (so long side is vertical 1->2): TL=1, TR=2, BR=3, BL=0
                Orientation(arrayOf(cwCorners[1], cwCorners[2], cwCorners[3], cwCorners[0]), 90),
                // Rotated 270° CW in image: TL=3, TR=0, BR=1, BL=2
                Orientation(arrayOf(cwCorners[3], cwCorners[0], cwCorners[1], cwCorners[2]), 270),
            )
        }

        val orderedOrientations = baseOrientations.sortedByDescending { o ->
            sampleCenterChroma(pixels, width, height, o.corners[2], shortEdge * 0.025)
        }

        val longEdge = max(edge0, edge1)
        val aspect = longEdge / shortEdge
        val orderedTiers = PunchTier.entries.sortedBy { t ->
            val dx = (t.cols - t.anchorSize).toDouble()
            val dy = (t.rows - t.anchorSize).toDouble()
            abs(aspect - (dx / dy))
        }

        for (orientation in orderedOrientations) {
            for (tier in orderedTiers) {
                val res = sampleAndDecodeTier(pixels, width, height, orientation, tier)
                if (res != null) return res
            }
        }
        return null
    }

    private data class Orientation(val corners: Array<Point>, val rotationDeg: Int)

    private fun sampleCenterChroma(
        pixels: IntArray,
        width: Int,
        height: Int,
        pt: Point,
        r: Double,
    ): Double {
        val ri = max(1, r.roundToInt())
        var maxC = 0.0
        var sumC = 0.0
        var n = 0
        for (dy in -ri..ri) {
            for (dx in -ri..ri) {
                val px = (pt.x + dx).roundToInt().coerceIn(0, width - 1)
                val py = (pt.y + dy).roundToInt().coerceIn(0, height - 1)
                val c = pixelChroma(pixels[py * width + px])
                sumC += c
                if (c > maxC) maxC = c
                n++
            }
        }
        return (sumC / max(1, n)) * 0.7 + maxC * 0.3
    }

    private fun sampleAndDecodeTier(
        pixels: IntArray,
        width: Int,
        height: Int,
        orientation: Orientation,
        tier: PunchTier,
    ): DecodeResult? {
        val aHalf = tier.anchorSize / 2.0
        val srcPts = arrayOf(
            Point(aHalf, aHalf),
            Point(tier.cols - aHalf, aHalf),
            Point(tier.cols - aHalf, tier.rows - aHalf),
            Point(aHalf, tier.rows - aHalf),
        )
        val H = computeHomography(srcPts, orientation.corners) ?: return null

        // Estimate background polarity from quiet mid-edge bands adjacent to anchor blocks.
        var bgSum = 0.0
        var bgCnt = 0
        // Sample the outer quiet strip slightly outside each anchor cell center.
        val quietSamples = listOf(
            Point(aHalf, -0.55),
            Point(tier.cols - aHalf, -0.55),
            Point(aHalf, tier.rows + 0.55),
            Point(tier.cols - aHalf, tier.rows + 0.55),
            Point(-0.55, tier.rows * 0.5),
            Point(tier.cols + 0.55, tier.rows * 0.5),
        )
        for (qs in quietSamples) {
            val pt = projectPoint(H, qs.x, qs.y)
            if (pt.x in 0.0..(width - 1).toDouble() && pt.y in 0.0..(height - 1).toDouble()) {
                bgSum += sampleArgbLumaBilinear(pixels, width, height, pt.x, pt.y)
                bgCnt++
            }
        }
        val estBg = if (bgCnt > 0) bgSum / bgCnt else 128.0
        val primaryLight = estBg > 135.0

        val cellPitch = hypot(
            orientation.corners[1].x - orientation.corners[0].x,
            orientation.corners[1].y - orientation.corners[0].y,
        ) / (tier.cols - tier.anchorSize)
        val sampleOffset = (cellPitch * 0.14).coerceIn(0.35, 1.8)

        val rawVals = DoubleArray(tier.cols * tier.rows)
        val dataVals = DoubleArray(tier.totalCells)
        var dIdx = 0
        for (y in 0 until tier.rows) {
            for (x in 0 until tier.cols) {
                if (tier.isAnchorCell(x, y)) continue
                val p = projectPoint(H, x + 0.5, y + 0.5)
                // 5-point compact Gaussian kernel centered on the hole (robust to JPEG ringing & tiny shift).
                val c0 = sampleArgbLumaBilinear(pixels, width, height, p.x, p.y)
                val c1 = sampleArgbLumaBilinear(pixels, width, height, p.x - sampleOffset, p.y)
                val c2 = sampleArgbLumaBilinear(pixels, width, height, p.x + sampleOffset, p.y)
                val c3 = sampleArgbLumaBilinear(pixels, width, height, p.x, p.y - sampleOffset)
                val c4 = sampleArgbLumaBilinear(pixels, width, height, p.x, p.y + sampleOffset)
                val v = c0 * 0.44 + (c1 + c2 + c3 + c4) * 0.14
                rawVals[y * tier.cols + x] = v
                dataVals[dIdx++] = v
            }
        }

        // Compute Otsu threshold and median threshold, testing primary polarity first.
        val otsuT = computeOtsuThreshold(dataVals)
        val sorted = dataVals.copyOf().also { it.sort() }
        val medT = sorted[sorted.size / 2]
        val midT = (sorted[(sorted.size * 0.15).toInt()] + sorted[(sorted.size * 0.85).toInt()]) * 0.5

        val polarities = listOf(primaryLight, !primaryLight)
        val thresholds = listOf(otsuT, midT, medT)

        for (isLight in polarities) {
            for (t in thresholds) {
                val bits = ByteArray(tier.cols * tier.rows)
                for (y in 0 until tier.rows) {
                    for (x in 0 until tier.cols) {
                        if (tier.isAnchorCell(x, y)) continue
                        val v = rawVals[y * tier.cols + x]
                        val bit = if (isLight) (if (v < t) 1 else 0) else (if (v > t) 1 else 0)
                        bits[y * tier.cols + x] = bit.toByte()
                    }
                }
                val payload = try {
                    BraunPunchCodec.decodeGrid(tier, bits)
                } catch (_: PunchDecodeException) {
                    null
                }
                if (payload != null) {
                    return DecodeResult(
                        payload = payload,
                        tier = tier,
                        corners = orientation.corners.toList(),
                        rotationDeg = orientation.rotationDeg,
                        isLightBody = isLight,
                    )
                }
            }
        }
        return null
    }

    private fun computeOtsuThreshold(values: DoubleArray): Double {
        val hist = IntArray(256)
        for (v in values) {
            hist[v.roundToInt().coerceIn(0, 255)]++
        }
        val total = values.size.toDouble()
        var sumAll = 0.0
        for (i in 0..255) sumAll += i * hist[i]

        var sumB = 0.0
        var wB = 0.0
        var maxVar = -1.0
        var bestT = 128
        for (t in 0..255) {
            wB += hist[t]
            if (wB <= 0.0) continue
            val wF = total - wB
            if (wF <= 0.0) break
            sumB += t * hist[t]
            val mB = sumB / wB
            val mF = (sumAll - sumB) / wF
            val diff = mB - mF
            val between = wB * wF * diff * diff
            if (between > maxVar) {
                maxVar = between
                bestT = t
            }
        }
        return bestT.toDouble()
    }

    /** Computes the exact 3×3 projective homography mapping 4 source points to 4 destination points. */
    private fun computeHomography(src: Array<Point>, dst: Array<Point>): DoubleArray? {
        val a = Array(8) { DoubleArray(8) }
        val b = DoubleArray(8)
        for (i in 0 until 4) {
            val sx = src[i].x
            val sy = src[i].y
            val dx = dst[i].x
            val dy = dst[i].y
            val r0 = i * 2
            val r1 = r0 + 1
            a[r0][0] = sx; a[r0][1] = sy; a[r0][2] = 1.0
            a[r0][6] = -sx * dx; a[r0][7] = -sy * dx
            b[r0] = dx

            a[r1][3] = sx; a[r1][4] = sy; a[r1][5] = 1.0
            a[r1][6] = -sx * dy; a[r1][7] = -sy * dy
            b[r1] = dy
        }
        val sol = solveLinear8(a, b) ?: return null
        return doubleArrayOf(sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6], sol[7], 1.0)
    }

    private fun projectPoint(h: DoubleArray, x: Double, y: Double): Point {
        val w = h[6] * x + h[7] * y + h[8]
        if (abs(w) < 1e-9) return Point(-1.0, -1.0)
        return Point((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w)
    }

    private fun solveLinear8(matrix: Array<DoubleArray>, rhs: DoubleArray): DoubleArray? {
        val n = 8
        val aug = Array(n) { r -> DoubleArray(n + 1) { c -> if (c < n) matrix[r][c] else rhs[r] } }
        for (col in 0 until n) {
            var pivot = col
            var best = abs(aug[col][col])
            for (r in col + 1 until n) {
                val v = abs(aug[r][col])
                if (v > best) {
                    best = v
                    pivot = r
                }
            }
            if (best < 1e-12) return null
            if (pivot != col) {
                val tmp = aug[col]; aug[col] = aug[pivot]; aug[pivot] = tmp
            }
            val div = aug[col][col]
            for (c in col..n) aug[col][c] /= div
            for (r in 0 until n) {
                if (r == col) continue
                val f = aug[r][col]
                if (f == 0.0) continue
                for (c in col..n) aug[r][c] -= f * aug[col][c]
            }
        }
        return DoubleArray(n) { aug[it][n] }
    }
}
