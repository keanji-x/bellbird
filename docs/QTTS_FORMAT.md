# `.qtts` Canonical Model Container Specification (`QTTS0001`, v1)

> **Core design principle: fully decouple storage format from device execution layout**
> 1. `.qtts` files on disk, in APK `assets/`, or in `.bbpack` **store only device-agnostic canonical compact quantized weights**—one model pack works across Snapdragon 8 Elite (`i8mm`), 8 Elite Gen 5 (`SME2`), 8 Gen 3, Dimensity, Apple Silicon, and x86.
> 2. Every tensor blob and optional pre-baked voice Prefix KV is strictly **64-byte aligned**, enabling Android `AssetFileDescriptor` zero-copy `mmap` (Gradle `noCompress "qtts"`).
> 3. On first device load, `voice-hal::RepackCache` reads `model_fingerprint` from the `.qtts` header and `IsaTier` probed via `getauxval`, lightly repacks weights online to the local microkernel layout (KleidiAI `Q4_0` tile), and atomically persists the `.repack` cache so subsequent cold starts `mmap` in `< 150ms`.
> 4. The Rust parser [`crates/voice-runtime/src/package.rs`](../crates/voice-runtime/src/package.rs) and the Python single source [`tools/qtts-packer/qtts_packer/header.py`](../tools/qtts-packer/qtts_packer/header.py) align byte-for-byte with this spec.

---

## 1. Overall File Layout (Little-Endian) <a name="1-&#x6587;&#x4EF6;&#x6574;&#x4F53;&#x5E03;&#x5C40;little-endian"></a>

```text
+-------------------------------------------------------------------+ 0x0000
| Fixed Header (128 bytes, Magic = "QTTS0001", CRC32 protected)     |
+-------------------------------------------------------------------+ 0x0080 (64B aligned)
| Section 1: Metadata JSON (model_arch, model_config, voices[])     |  (<= 1 MiB)
+-------------------------------------------------------------------+ (64B aligned)
| Section 2: Vocabulary & Token Remap Table (optional)              |  (<= 24 MiB)
+-------------------------------------------------------------------+ (64B aligned)
| Section 3: Pre-baked Voice Prefix KV Index (optional)             |  (<= 4 MiB)
+-------------------------------------------------------------------+ (64B aligned)
| Section 4: Tensor Index Table                                     |  (<= 4 MiB, <= 65,536 tensors)
+-------------------------------------------------------------------+ (64B aligned)
| Section 5: 64B-Aligned Binary Payload Blobs                       |
|   - Optional pre-baked Prefix KV K/V buffers (per curated voice)  |
|   - Canonical Tensor payloads (F32/F16/BF16/Q8_0G32/Q4_0G32/Q8_ROW)|
+-------------------------------------------------------------------+ EOF
```

**Header validation invariants** (enforced by Rust `package.rs` and Python `qtts_packer/header.py`):
- Empty optional sections (`len == 0`) **must** set `offset = 0`.
- Non-empty sections (`len > 0`) must be **64-byte aligned**, strictly monotonically increasing from `offset >= 128`, pairwise non-overlapping, with `offset + len <= file_size`.
- `metadata_len` must satisfy `> 0` and `<= 1 MiB`; `tensor_count <= 65,536` and `tensor_count <= tensor_index_len / 60`.

---

## 2. Fixed Header (128 Bytes) <a name="2-fixed-header128-bytes"></a>

| Offset | Size | Type | Field | Description |
| :--- | :---: | :--- | :--- | :--- |
| `0` | 8 | `[u8; 8]` | `magic` | Fixed ASCII `"QTTS0001"` |
| `8` | 4 | `u32` | `version` | Format version; currently `1` |
| `12` | 4 | `u32` | `flags` | Bit0: `ENCODER_STRIPPED` (`1`)<br>Bit1: `VOCAB_PRUNED` (`2`)<br>Bit2: `HAS_PREFIX_KV` (`4`) |
| `16` | 16 | `[u8; 16]` | `model_fingerprint` | 128-bit model fingerprint (first 16 bytes of SHA-256), binding key for `RepackCache` and ABI v3 `accel_bundle_manifest.json` |
| `32` | 8 | `u64` | `metadata_offset` | File offset of Metadata JSON section |
| `40` | 8 | `u64` | `metadata_len` | Byte length of Metadata JSON section (`1..=1 MiB`) |
| `48` | 8 | `u64` | `vocab_offset` | File offset of vocab/tokenizer section (optional) |
| `56` | 8 | `u64` | `vocab_len` | Byte length of vocab section (`<= 24 MiB`) |
| `64` | 8 | `u64` | `prefix_kv_offset` | File offset of pre-baked Prefix KV index section (optional) |
| `72` | 8 | `u64` | `prefix_kv_len` | Byte length of Prefix KV index section (`<= 4 MiB`) |
| `80` | 8 | `u64` | `tensor_index_offset` | File offset of Tensor index table |
| `88` | 8 | `u64` | `tensor_index_len` | Byte length of Tensor index table (`<= 4 MiB`) |
| `96` | 4 | `u32` | `tensor_count` | Total tensor count (`<= 65,536`) |
| `100` | 4 | `u32` | `header_crc32` | IEEE CRC32 over the first 100 bytes of Header |
| `104` | 24 | `[u8; 24]` | `reserved` | Reserved; must be zero |

---

## 3. Section 1: Metadata JSON & Active Model Families <a name="3-section-1-metadata-json-&#x4E0E;&#x6D3B;&#x8DC3;&#x6A21;&#x578B;&#x5BB6;&#x65CF;"></a>

A UTF-8 JSON object serving as the single metadata source of truth for both clients and core engine. When `model_arch` is omitted, the parser defaults to empty string `""` (no longer falling back to retired `qwen3_tts`).

### Active `model_arch` Families <a name="&#x5F53;&#x524D;&#x6D3B;&#x8DC3;-model_arch-&#x5BB6;&#x65CF;"></a>

| `model_arch` | Description | Typical packer | Sample rate / Frame rate | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `voxcpm2` (and legacy `voxcpm15`) | Flagship on-device multilingual TTS & zero-shot voice cloning | `tools/qtts-packer` (`voxcpm15.py`) | `48000` Hz (`voxcpm2`) / `44100` Hz (`voxcpm15`) / `6.25` Hz | Supports CPU / heterogeneous NPU and `npu_only` slim packs |
| `ming_dense` | Ming 3.0 TTS 0.5B Dense hybrid backend | `tools/ming-export/pack.py` | `44100` Hz (service layer may resample to `24000`) / `12.5` Hz | 24-layer LM uses `Q8_ROW`, includes built-in IP voices |
| `prosody_lm` | Audiobook emotion/prosody classifier side model | `tools/qtts-packer/pack_prosody_q8.py` | `24000` Hz / `0.0` Hz | Self-describing index layout (no `prefix_kv`, full-vocab identity map, `Q8_0_G32` zero repack) |
| `ace_music` | ACE Music Flash offline music generation | `tools/ace-flash/npu/pack_ace_qtts.py` | `48000` Hz / `25.0` Hz | Carries `capacity`/`frames`/`prompt_max`/`lyrics_max`/`text_budget` |

> **Full-NPU Slim Container (`model_config.npu_only = true`)**\
> Under VoxCPM2's Full-NPU configuration, 5 precompiled NPU subgraphs already host `base_lm`, `residual_lm`, `feat_encoder` (incl. `enc_to_lm_proj`), and `feat_decoder` (LocDiT). [`tools/qtts-packer/prune_npu_slim.py`](../tools/qtts-packer/prune_npu_slim.py) strips those 6 redundant CPU weight prefixes, keeps CPU-required tensors like `base_lm.embed_tokens.weight` (optionally quantized to `Q8_0_G32` via `--quantize-embed-q8`) and `audio_vae.*`, writes `model_config.npu_only = true` and `npu_slim_pruned_prefixes`, and recomputes the 128-bit fingerprint and CRC32.

### Example: VoxCPM2 Metadata JSON <a name="&#x793A;&#x4F8B;voxcpm2-metadata-json"></a>

```json
{
  "model_arch": "voxcpm2",
  "model_id": "openbmb/VoxCPM2",
  "preset": "voxcpm-2",
  "sample_rate": 48000,
  "frame_rate_hz": 6.25,
  "num_codebooks": 0,
  "architecture": {
    "lm_layers": 28,
    "residual_lm_layers": 8,
    "encoder_layers": 12,
    "dit_layers": 12,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_kv_heads": 2,
    "patch_size": 4,
    "feat_dim": 64
  },
  "model_config": {
    "npu_only": true
  },
  "voices": [
    {
      "voice_id": "voxcpm_default",
      "display_name": "VoxCPM2 \u9ed8\u8ba4\u97f3\u8272 (48kHz)",
      "language_tag": "zh-CN",
      "preview_text": "\u591c\u8272\u5982\u58a8\uff0c\u98ce\u7a7f\u8fc7\u9752\u77f3\u957f\u8857\uff0c\u8fdc\u5904\u7684\u706f\u7b3c\u5728\u96e8\u96fe\u91cc\u8f7b\u8f7b\u6447\u6643\u3002"
    }
  ]
}
```

### Example: Ming 3.0 Dense Metadata JSON <a name="&#x793A;&#x4F8B;ming-30-dense-metadata-json"></a>

```json
{
  "model_arch": "ming_dense",
  "model_id": "ming-3.0-tts-0.5b",
  "preset": "ming_dense",
  "sample_rate": 44100,
  "frame_rate_hz": 12.5,
  "model_config": { "...": "Ming prompt templates, seed, and arch parameters" },
  "voices": [
    {
      "voice_id": "lingxiaorou",
      "display_name": "\u7075\u5c0f\u67d4",
      "language_tag": "zh-CN",
      "preview_text": "..."
    }
  ]
}
```

---

## 4. Section 2: Vocabulary & Token Remap Table (Optional) <a name="4-section-2-vocabulary--token-remap-table&#x53EF;&#x9009;"></a>

Stores the tokenizer JSON and optional token ID remap table (when no vocab pruning is needed, e.g., `ming_dense` and `prosody_lm`, writes the identity map `pruned_to_orig_ids = [0, 1, ..., vocab_size - 1]`):

| Offset | Size | Type | Field |
| :--- | :---: | :--- | :--- |
| `0` | 4 | `u32` | `vocab_count` |
| `4` | 4 | `u32` | `orig_vocab_size` |
| `8` | 4 | `u32` | `tokenizer_json_len` |
| `12` | 4 | `u32` | `reserved` (`0`) |
| `16` | `4 * vocab_count` | `[u32]` | `pruned_to_orig_ids`: `pruned_id -> original_token_id` |
| `16 + 4*N` | `tokenizer_json_len` | `[u8]` | Tokenizer JSON byte stream |

---

## 5. Section 3: Pre-baked Voice Prefix KV Index (Optional) <a name="5-section-3-pre-baked-voice-prefix-kv-index&#x53EF;&#x9009;"></a>

Optional pre-baked Prefix KV caches for built-in voices, loaded directly at runtime to skip prefix prefill. Containers not using this mechanism (such as `prosody_lm`, `ace_music`, or models using runtime prompt templates) set both `prefix_kv_offset` and `prefix_kv_len` to `0`.

* Header: `voice_count: u32`, `reserved: u32`
* Repeat `voice_count` times:
  * `voice_id_len: u32`, `voice_id: [u8; voice_id_len]`
  * `num_layers: u32`, `prefix_len: u32`, `num_kv_heads: u32`, `head_dim: u32`
  * `kv_dtype: u16` (`1 = F16`, `3 = Q8_0G32`), `reserved: u16`
  * `k_offset: u64`, `k_len: u64` (64B aligned, shape `[num_layers, prefix_len, num_kv_heads, head_dim]`)
  * `v_offset: u64`, `v_len: u64` (64B aligned, shape `[num_layers, prefix_len, num_kv_heads, head_dim]`)

---

## 6. Section 4 & 5: Tensor Index & Device-Agnostic Canonical Payload <a name="6-section-4--5-tensor-index-&#x4E0E;&#x8BBE;&#x5907;&#x65E0;&#x5173;&#x89C4;&#x8303;&#x5316;-payload"></a>

Each Tensor index entry has a 56-byte fixed part + `4 + name_len` (minimum `60` bytes):
* `name_len: u32`, `name: [u8; name_len]`
* `module: u16`: `0 = TextEmbedding`, `1 = Talker`, `2 = CodePredictor`, `3 = Code2Wav`, `4 = Other` (historical v1 wire enum values, retained for backward compatibility with existing `.qtts` packs)
* `dtype: u16`: `0 = F32`, `1 = F16`, `2 = BF16`, `3 = Q8_0G32`, `4 = Q4_0G32`, `5 = Q8_ROW`
* `group_size: u16`: `0` (floating-point or per-row `Q8_ROW`) or `32` (block-quantized `Q4_0G32` / `Q8_0G32`)
* `ndim: u16` (`1..=4`)
* `shape: [u64; 4]` (2D weights fixed to row-major `[N, K]`)
* `data_offset: u64` (absolute file offset, 64-byte aligned)
* `data_len: u64`

### Canonical Quantized Payload Layouts (Zero-Copy Feed to Arm KleidiAI) <a name="&#x89C4;&#x8303;&#x5316;&#x91CF;&#x5316;-payload-&#x5E03;&#x5C40;&#x4E0E;-arm-kleidiai-&#x96F6;&#x62F7;&#x8D1D;&#x5BF9;&#x63A5;"></a>

1. **`Q4_0G32` (`[N, K]`, `group_size = 32`)**:
   * Leading block: `scales_bf16`, `N * (K / 32) * 2` bytes (`scale = max_signed / -8.0` cast to BF16).
   * Zero-padded to **64-byte alignment**.
   * Trailing block: `quants_qsu4`, `N * (K / 2)` bytes; low 4 bits hold `K+0`, high 4 bits hold `K+1`, stored unsigned as `u = clamp(round(w / scale), -8, 7) + 8`.
   * Feeds directly into Arm KleidiAI `kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0` with no intermediate unpack buffer on first-load repack.
2. **`Q8_0G32` (`[N, K]`, `group_size = 32`)**:
   * Leading block: `scales_bf16`, `N * (K / 32) * 2` bytes (`scale = max(|w|) / 127.0` cast to BF16).
   * Zero-padded to **64-byte alignment**.
   * Trailing block: `quants_i8`, `N * K` bytes of signed `i8`.
3. **`Q8_ROW` (`[N, K]`, `group_size = 0`)**:
   * Requires `1 <= K <= 131071` (guarantees no int32 accumulator overflow).
   * Leading block: `N` little-endian finite positive FP32 scales.
   * Trailing block: `N * K` row-major signed `i8`. Platform-specific interleaved layouts are forbidden. Older readers reject unknown dtypes.
4. **Encoder / redundant weight stripping notes**:
   * Full `voxcpm2` packs retain `audio_vae.encoder` for zero-shot voice cloning; Full-NPU slim packs strip `base_lm.layers.`, `base_lm.norm.`, `residual_lm.`, `feat_encoder.`, `enc_to_lm_proj.`, and `feat_decoder.` via `prune_npu_slim.py` once hosted by NPU subgraphs.
   * All packers share `quantize_q4_0_g32` / `quantize_q8_0_g32` from [`tools/qtts-packer/qtts_packer/quant.py`](../tools/qtts-packer/qtts_packer/quant.py) as the sole quantization implementation.
