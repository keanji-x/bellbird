"""Compare two aligned PCM16 files, reporting differences in integer PCM units."""

import array
import math
import sys
import wave


def read(path):
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            48000,
            2,
            2,
        ):
            sys.exit("Expected 48 kHz stereo PCM16")
        frames = wav.getnframes()
        samples = array.array("h", wav.readframes(frames))
        if not frames or len(samples) != 2 * frames:
            sys.exit("Empty or incomplete WAV")
        if sys.byteorder != "little":
            samples.byteswap()
        return samples


if __name__ == "__main__":
    reference, candidate = map(read, sys.argv[1:])
    if len(reference) != len(candidate):
        sys.exit("Duration mismatch")
    peak = changed = energy = noise = 0
    for a, b in zip(reference, candidate):
        difference = abs(a - b)
        peak = max(peak, difference)
        changed += difference != 0
        energy += a * a
        noise += difference * difference
    if not energy:
        sys.exit("Silent reference")
    snr = 10 * math.log10(energy / noise) if noise else math.inf
    print(f"peak_delta={peak} changed={changed / len(reference):.3%} snr_db={snr:.2f}")
