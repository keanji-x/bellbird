"""Package the Ming dense checkpoint with its upstream IP prompt contract."""

import argparse
import json
from pathlib import Path

import numpy as np
from qtts_packer.format import (
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.packer import encode_tensor_payload
from qtts_packer.safetensors_io import iter_safetensors_file
from qtts_packer.vocab_prune import PrunedVocab
from tokenizers import Tokenizer


def prompt(root):
    import prompt_contract
    import tts_tasks

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))

    class Adapter:
        def encode(self, value, add_special_tokens=False):
            return tokenizer.encode(value, add_special_tokens=add_special_tokens).ids

        def convert_tokens_to_ids(self, value):
            return tokenizer.token_to_id(value)

    tok = Adapter()
    prompt_contract.validate_tokenizer(tok, "dense")
    marker = "独立测试文本"
    ids, slots, _ = prompt_contract.build_input_ids(
        tok,
        "dense",
        tts_tasks.build_tts_prompt("zh"),
        marker,
        num_speakers=1,
        instruction=tts_tasks.build_task_instruction("IP", ip="灵小柔"),
    )
    body = tok.encode(marker)
    matches = [i for i in range(len(ids)) if ids[i : i + len(body)] == body]
    if len(matches) != 1 or len(slots) != 1 or slots[0] >= matches[0]:
        raise ValueError("unexpected dense IP prompt layout")
    return {
        "prefix": ids[: matches[0]],
        "suffix": ids[matches[0] + len(body) :],
        "speaker_pad": slots[0],
    }


def pack(root, output):
    cfg = json.loads((root / "config.json").read_text())["llm_config"]
    expected = {
        "hidden_size": 896,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "intermediate_size": 4864,
        "rope_theta": 1e6,
        "rms_norm_eps": 1e-6,
    }
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("only the 0.5B dense architecture is supported")
    metadata = {
        "model_arch": "ming_dense",
        "model_id": "ming-3.0-tts-0.5b",
        "preset": "ming_dense",
        "sample_rate": 44100,
        "frame_rate_hz": 12.5,
        "model_config": prompt(root),
        "voices": [
            {
                "voice_id": "lingxiaorou",
                "display_name": "灵小柔",
                "language_tag": "zh-CN",
                "preview_text": "你好，欢迎来到青石镇。",
            }
        ],
    }
    vocab = PrunedVocab(
        cfg["vocab_size"],
        np.arange(cfg["vocab_size"], dtype="<u4"),
        (root / "tokenizer.json").read_bytes(),
    )
    blobs = []

    def add(name, a, dtype=QuantDType.F32, module=TensorModule.TALKER):
        blobs.append(
            TensorBlob(
                name, module, dtype, 0, a.shape, encode_tensor_payload(a, dtype, 0)
            )
        )

    lm = {}
    for key, a, _ in iter_safetensors_file(root / "model.safetensors"):
        if key == "model.model.embed_tokens.weight":
            add("embeddings", a, QuantDType.BF16, TensorModule.TEXT_EMBEDDING)
        elif key.startswith("model.model.layers."):
            lm[key.removeprefix("model.model.layers.")] = a
        elif key in (
            "model.model.norm.weight",
            "stop_head.bias",
            "stop_head.weight",
            "audio.decoder.fc1.weight",
            "audio.decoder.fc1.bias",
        ):
            add(key, a)
    for i in range(24):

        def get(name, i=i):
            return lm.pop(f"{i}.{name}")

        prefix = f"layers.{i}."
        for key in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            add(prefix + key, get(key))
        qkv = [f"self_attn.{letter}_proj" for letter in "qkv"]
        add(prefix + "bias", np.concatenate([get(k + ".bias") for k in qkv]))
        for name, keys in [
            ("qkv", qkv),
            ("out", ["self_attn.o_proj"]),
            ("gate_up", ["mlp.gate_proj", "mlp.up_proj"]),
            ("down", ["mlp.down_proj"]),
        ]:
            add(
                prefix + name,
                np.concatenate([get(k + ".weight") for k in keys]),
                QuantDType.Q8_ROW,
            )
    return write_qtts_container(output, metadata, blobs, vocab, [], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(pack(args.root, args.output).hex())
