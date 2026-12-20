"""Check an uncompressed 16-bit PCM result. Does not evaluate singing."""

import array
import math
import sys
import wave

with wave.open(sys.argv[1], "rb") as wav:
    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (48000, 2, 2):
        sys.exit("Expected 48 kHz stereo PCM16. Check the output format.")
    frames = wav.getnframes()
    samples = array.array("h", wav.readframes(frames))
    if not frames or len(samples) != frames * 2:
        sys.exit("Empty or truncated WAV")
    if sys.byteorder != "little":
        samples.byteswap()
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    if not rms:
        sys.exit("Silent WAV")
    print(
        f"duration_s={frames / 48000:.3f} rms_dbfs={20 * math.log10(rms / 32768):.1f}"
    )
