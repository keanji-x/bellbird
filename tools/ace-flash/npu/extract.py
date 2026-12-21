"""Extract only the floating-point waveform decoder in the audio.cpp Flash GGUF."""

import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFValueType


class WeightsOnly(GGUFReader):
    def _get_field_parts(self, orig_offs, raw_type):
        # gguf 0.19 expands embedded tokenizer bytes into millions of arrays.
        # The weight reader never consumes byte-array metadata.
        if raw_type == GGUFValueType.ARRAY:
            element = self._get(orig_offs, np.uint32)
            if element[0] == GGUFValueType.UINT8:
                length = int(self._get(orig_offs + 4, np.uint64)[0])
                return 12 + length, [], [], [GGUFValueType.ARRAY, GGUFValueType.UINT8]
        return super()._get_field_parts(orig_offs, raw_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reader = WeightsOnly(args.gguf)
    weights = {
        t.name.removeprefix("decoder/"): t.data
        for t in reader.tensors
        if t.name.startswith("decoder/")
    }
    if len(weights) != 68 or any(
        w.dtype not in (np.float32, np.float16) for w in weights.values()
    ):
        raise ValueError(f"Unexpected Flash decoder layout ({len(weights)} tensors)")
    np.savez(args.output, **weights)


if __name__ == "__main__":
    main()
