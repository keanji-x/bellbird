package io.bellbird.tts.packaging

import java.math.BigInteger
import java.security.MessageDigest
import java.util.Locale

/**
 * Pure-Kotlin RFC 8032 Ed25519 signature verifier using only JDK stdlib (`BigInteger` +
 * `SHA-512`). Zero external dependencies; works identically on JVM 17 and Android API 28–35.
 *
 * Security invariants enforced (strict verification per RFC 8032 Section 5.1.7):
 * - Exact lengths: public key = 32 bytes, signature = 64 bytes.
 * - Rejects non-canonical scalar `S >= L` (prevents signature malleability).
 * - Strictly decodes both `R` and `A`: rejects `y >= p`, non-square `x^2`, and non-canonical
 *   negative zero (`x == 0 && signBit == 1`).
 * - Verifies the exact cofactorless curve equation `[S]B == R + [k]A` in extended twisted
 *   Edwards coordinates `(X, Y, Z, T)`.
 */
internal object Ed25519Verifier {
    private val ZERO = BigInteger.ZERO
    private val ONE = BigInteger.ONE
    private val TWO = BigInteger.valueOf(2)
    private val FOUR = BigInteger.valueOf(4)
    private val FIVE = BigInteger.valueOf(5)
    private val EIGHT = BigInteger.valueOf(8)

    // Field prime p = 2^255 - 19
    private val P: BigInteger = ONE.shiftLeft(255).subtract(BigInteger.valueOf(19))

    // Group order L = 2^252 + 27742317777372353535851937790883648493
    internal val L: BigInteger = ONE.shiftLeft(252).add(
        BigInteger("27742317777372353535851937790883648493"),
    )

    // d = -121665 * 121666^(-1) mod p
    private val D: BigInteger = BigInteger.valueOf(-121665)
        .multiply(BigInteger.valueOf(121666).modInverse(P))
        .mod(P)

    private val TWO_D: BigInteger = TWO.multiply(D).mod(P)

    // sqrt(-1) mod p = 2^((p - 1) / 4) mod p
    private val SQRT_M1: BigInteger = TWO.modPow(P.subtract(ONE).divide(FOUR), P)

    // (p - 5) / 8 for RFC 8032 Section 5.1.3 square-root exponent
    private val P_MINUS_5_DIV_8: BigInteger = P.subtract(FIVE).divide(EIGHT)

    private val HEX_64_REGEX = Regex("^[0-9a-f]{64}$")
    private val HEX_128_REGEX = Regex("^[0-9a-f]{128}$")

    private class ExtPoint(
        val x: BigInteger,
        val y: BigInteger,
        val z: BigInteger,
        val t: BigInteger,
    )

    private val NEUTRAL = ExtPoint(ZERO, ONE, ONE, ZERO)

    // Base point B = (Bx, 4/5 mod p) with even Bx.
    private val BASE_POINT: ExtPoint = run {
        val by = FOUR.multiply(FIVE.modInverse(P)).mod(P)
        val bx = recoverX(by, signBit = 0)
            ?: error("Failed to initialize Ed25519 base point")
        ExtPoint(bx, by, ONE, bx.multiply(by).mod(P))
    }

    private fun recoverX(y: BigInteger, signBit: Int): BigInteger? {
        if (y.signum() < 0 || y >= P) return null
        val y2 = y.multiply(y).mod(P)
        val u = y2.subtract(ONE).mod(P)
        val v = D.multiply(y2).add(ONE).mod(P)

        val v2 = v.multiply(v).mod(P)
        val v3 = v2.multiply(v).mod(P)
        val v7 = v3.multiply(v3).mod(P).multiply(v).mod(P)

        var x = u.multiply(v3).mod(P)
            .multiply(u.multiply(v7).mod(P).modPow(P_MINUS_5_DIV_8, P))
            .mod(P)

        val vx2 = v.multiply(x).mod(P).multiply(x).mod(P)
        if (vx2 == u) {
            // Valid root as-is.
        } else if (vx2 == P.subtract(u).mod(P)) {
            x = x.multiply(SQRT_M1).mod(P)
        } else {
            return null
        }

        if (x.signum() == 0 && signBit == 1) {
            // RFC 8032 Section 5.1.3: negative zero is non-canonical.
            return null
        }
        val parity = if (x.testBit(0)) 1 else 0
        if (parity != signBit) {
            x = P.subtract(x).mod(P)
        }
        return x
    }

    private fun decodePoint(encoded: ByteArray): ExtPoint? {
        if (encoded.size != 32) return null
        val signBit = (encoded[31].toInt() ushr 7) and 1
        val copy = encoded.copyOf()
        copy[31] = (copy[31].toInt() and 0x7F).toByte()
        val y = leBytesToBigInt(copy)
        if (y >= P) return null
        val x = recoverX(y, signBit) ?: return null
        return ExtPoint(x, y, ONE, x.multiply(y).mod(P))
    }

    private fun pointAdd(p1: ExtPoint, p2: ExtPoint): ExtPoint {
        val a = p1.y.subtract(p1.x).mod(P).multiply(p2.y.subtract(p2.x).mod(P)).mod(P)
        val b = p1.y.add(p1.x).mod(P).multiply(p2.y.add(p2.x).mod(P)).mod(P)
        val c = p1.t.multiply(TWO_D).mod(P).multiply(p2.t).mod(P)
        val d = p1.z.multiply(TWO).mod(P).multiply(p2.z).mod(P)
        val e = b.subtract(a).mod(P)
        val f = d.subtract(c).mod(P)
        val g = d.add(c).mod(P)
        val h = b.add(a).mod(P)
        return ExtPoint(
            x = e.multiply(f).mod(P),
            y = g.multiply(h).mod(P),
            z = f.multiply(g).mod(P),
            t = e.multiply(h).mod(P),
        )
    }

    private fun scalarMul(point: ExtPoint, scalar: BigInteger): ExtPoint {
        var result = NEUTRAL
        var addend = point
        var k = scalar
        while (k.signum() > 0) {
            if (k.testBit(0)) {
                result = pointAdd(result, addend)
            }
            addend = pointAdd(addend, addend)
            k = k.shiftRight(1)
        }
        return result
    }

    private fun pointEquals(p1: ExtPoint, p2: ExtPoint): Boolean {
        val lhsX = p1.x.multiply(p2.z).mod(P)
        val rhsX = p2.x.multiply(p1.z).mod(P)
        val lhsY = p1.y.multiply(p2.z).mod(P)
        val rhsY = p2.y.multiply(p1.z).mod(P)
        return lhsX == rhsX && lhsY == rhsY
    }

    private fun leBytesToBigInt(bytes: ByteArray): BigInteger {
        val be = ByteArray(bytes.size)
        for (i in bytes.indices) {
            be[bytes.size - 1 - i] = bytes[i]
        }
        return BigInteger(1, be)
    }

    internal fun hexToBytes(hex: String): ByteArray {
        val len = hex.length
        require(len % 2 == 0) { "Odd hex length: $len" }
        val out = ByteArray(len / 2)
        for (i in out.indices) {
            val hi = hex[i * 2].digitToInt(16)
            val lo = hex[i * 2 + 1].digitToInt(16)
            out[i] = ((hi shl 4) or lo).toByte()
        }
        return out
    }

    /**
     * Parses a comma-separated list of 64-character lowercase hex Ed25519 public keys.
     * Blank entries are skipped; malformed entries are rejected (ignored) so a typo cannot
     * weaken trust.
     */
    fun parseTrustedPublicKeys(csv: String): List<ByteArray> {
        if (csv.isBlank()) return emptyList()
        return csv.split(',')
            .map { it.trim().lowercase(Locale.ROOT) }
            .filter { HEX_64_REGEX.matches(it) }
            .distinct()
            .map(::hexToBytes)
    }

    /**
     * Returns `true` when [point] is in the small-order torsion subgroup (`8 * point == Identity`),
     * covering both the neutral element `(0, 1)` and all 7 non-trivial small-order points.
     */
    private fun isSmallOrderPoint(point: ExtPoint): Boolean {
        val p2 = pointAdd(point, point)
        val p4 = pointAdd(p2, p2)
        val p8 = pointAdd(p4, p4)
        return pointEquals(p8, NEUTRAL)
    }

    /**
     * Verifies an Ed25519 [signature] (64 bytes) over [message] under [publicKey] (32 bytes).
     * Returns `false` on any invalid encoding, small-order/identity public key, non-canonical
     * scalar, or signature mismatch.
     */
    fun verify(message: ByteArray, signature: ByteArray, publicKey: ByteArray): Boolean {
        if (publicKey.size != 32 || signature.size != 64) return false

        val rBytes = signature.copyOfRange(0, 32)
        val sBytes = signature.copyOfRange(32, 64)
        val s = leBytesToBigInt(sBytes)
        if (s.signum() < 0 || s >= L) return false

        val rPoint = decodePoint(rBytes) ?: return false
        val aPoint = decodePoint(publicKey) ?: return false
        if (isSmallOrderPoint(aPoint)) return false

        val sha512 = MessageDigest.getInstance("SHA-512")
        sha512.update(rBytes)
        sha512.update(publicKey)
        sha512.update(message)
        val k = leBytesToBigInt(sha512.digest()).mod(L)

        val lhs = scalarMul(BASE_POINT, s)
        val rhs = pointAdd(rPoint, scalarMul(aPoint, k))
        return pointEquals(lhs, rhs)
    }

    /**
     * Verifies a 128-char lowercase hex Ed25519 signature over [message] against any key in
     * [trustedPublicKeys].
     */
    fun verifyHexAny(
        message: ByteArray,
        signatureHex: String,
        trustedPublicKeys: List<ByteArray>,
    ): Boolean {
        if (trustedPublicKeys.isEmpty()) return false
        if (!HEX_128_REGEX.matches(signatureHex)) return false
        val sigBytes = hexToBytes(signatureHex)
        return trustedPublicKeys.any { pubKey -> verify(message, sigBytes, pubKey) }
    }
}
