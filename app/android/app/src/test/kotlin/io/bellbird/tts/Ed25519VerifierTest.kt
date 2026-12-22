package io.bellbird.tts

import io.bellbird.tts.packaging.Ed25519Verifier
import java.math.BigInteger
import java.nio.charset.StandardCharsets
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Ed25519VerifierTest {

    private fun hex(s: String): ByteArray = Ed25519Verifier.hexToBytes(s)

    private fun bigIntToLe32(v: BigInteger): ByteArray {
        val be = v.toByteArray()
        val out = ByteArray(32)
        for (i in be.indices) {
            val idx = be.size - 1 - i
            if (idx < 32) {
                out[idx] = be[i]
            }
        }
        return out
    }

    @Test
    fun verifiesRfc8032Section71Test1EmptyMessage() {
        val pub = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        val sig = hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        assertTrue(Ed25519Verifier.verify(ByteArray(0), sig, pub))
    }

    @Test
    fun verifiesRfc8032Section71Test2SingleByte() {
        val pub = hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        val msg = hex("72")
        val sig = hex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da" +
                "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        assertTrue(Ed25519Verifier.verify(msg, sig, pub))
    }

    @Test
    fun verifiesRfc8032Section71Test3TwoBytes() {
        val pub = hex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
        val msg = hex("af82")
        val sig = hex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac" +
                "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        )
        assertTrue(Ed25519Verifier.verify(msg, sig, pub))
    }

    @Test
    fun verifiesPythonCryptographyGeneratedVector() {
        val pubHex = "709d1b50c34325399b880f2f4135e9235f7fe9c1bb60b41202700c041d711012"
        val msg = """{"packId":"voxcpm2-v4-v79","packSchemaVersion":1}""".toByteArray(StandardCharsets.UTF_8)
        val sigHex =
            "da3b5027f86d3fd9da5ceb1fd82d40e8ccfb60e4c57e0b3aa4e8ec87b0aa8db7" +
                "f5fd39ca8b2408f01f8ab8da284c5d4379c28cc7d3881d292e6f0842c7f63703"
        val keys = Ed25519Verifier.parseTrustedPublicKeys(pubHex)
        assertEquals(1, keys.size)
        assertTrue(Ed25519Verifier.verifyHexAny(msg, sigHex, keys))
    }

    @Test
    fun rejectsTamperedMessageSignatureWrongKeyAndBadLengths() {
        val pub = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        val wrongPub = hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        val sig = hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )

        assertFalse(Ed25519Verifier.verify(byteArrayOf(0x01), sig, pub))
        assertFalse(Ed25519Verifier.verify(ByteArray(0), sig, wrongPub))
        assertFalse(Ed25519Verifier.verify(ByteArray(0), sig.copyOf(63), pub))
        assertFalse(Ed25519Verifier.verify(ByteArray(0), sig, pub.copyOf(31)))

        val badSig = sig.copyOf()
        badSig[10] = (badSig[10].toInt() xor 0x01).toByte()
        assertFalse(Ed25519Verifier.verify(ByteArray(0), badSig, pub))
    }

    @Test
    fun rejectsNonCanonicalSGreaterOrEqualToL() {
        val pub = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        val sig = hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        // Compute S + L (mathematically equivalent mod L, but MUST be rejected as malleable).
        val sBytes = sig.copyOfRange(32, 64)
        val s = BigInteger(1, sBytes.reversedArray())
        val malleableS = bigIntToLe32(s.add(Ed25519Verifier.L))
        val malleableSig = sig.copyOfRange(0, 32) + malleableS
        assertFalse(Ed25519Verifier.verify(ByteArray(0), malleableSig, pub))
    }

    @Test
    fun rejectsNonCanonicalPointEncodings() {
        val sig = hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        val pub = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")

        // y = 1 with signBit = 1 -> x == 0 && signBit == 1 (non-canonical negative zero).
        val negZeroPoint = ByteArray(32)
        negZeroPoint[0] = 1
        negZeroPoint[31] = 0x80.toByte()
        assertFalse(Ed25519Verifier.verify(ByteArray(0), sig, negZeroPoint))
        assertFalse(Ed25519Verifier.verify(ByteArray(0), negZeroPoint + sig.copyOfRange(32, 64), pub))

        // y >= p (all 0xFF except MSB cleared -> 2^255 - 1 >= 2^255 - 19).
        val yGeP = ByteArray(32) { 0xFF.toByte() }
        yGeP[31] = 0x7F.toByte()
        assertFalse(Ed25519Verifier.verify(ByteArray(0), sig, yGeP))
    }

    @Test
    fun parseTrustedPublicKeysFiltersMalformedAndDeduplicates() {
        val k1 = "d80cfa1a9ab709d658684f760ce4f8f6e7af8290a0c9e247fe79762d6385e5ca"
        val k2 = "709d1b50c34325399b880f2f4135e9235f7fe9c1bb60b41202700c041d711012"
        val parsed = Ed25519Verifier.parseTrustedPublicKeys(" $k1 , BAD , , ${k1.uppercase()}, $k2 ")
        assertEquals(2, parsed.size)
        assertTrue(parsed[0].contentEquals(hex(k1)))
        assertTrue(parsed[1].contentEquals(hex(k2)))
        assertTrue(Ed25519Verifier.parseTrustedPublicKeys("").isEmpty())
    }

    @Test
    fun rejectsIdentityAndSmallOrderTorsionPublicKeys() {
        val torsionKeys = listOf(
            // Order 1: identity (0, 1)
            "0100000000000000000000000000000000000000000000000000000000000000",
            // Order 2: (0, p - 1)
            "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
            // Order 4: (+/-sqrt(-1), 0)
            "0000000000000000000000000000000000000000000000000000000000000000",
            "0000000000000000000000000000000000000000000000000000000000000080",
            // Order 8
            "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
        )
        // Construct R = identity, S = 0: satisfies [0]B == Identity + [k]*Identity for any torsion A!
        val forgedSig = hex(
            "0100000000000000000000000000000000000000000000000000000000000000" +
                "0000000000000000000000000000000000000000000000000000000000000000",
        )
        for (tk in torsionKeys) {
            assertFalse(
                "Torsion/identity public key must be rejected: $tk",
                Ed25519Verifier.verify(ByteArray(0), forgedSig, hex(tk)),
            )
        }
    }
}
