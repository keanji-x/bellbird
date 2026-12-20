# `.qtts` Canonical Model Container Specification (`QTTS0001`, v1)

> **核心设计原则：存储格式与设备执行布局彻底解耦**
> 1. 磁盘 / APK `assets/` 中的 `.qtts` 文件**永远只存储设备无关的标准紧凑量化权重**，一份模型包通吃骁龙 8 Elite (`i8mm`)、8 Elite Gen 5 (`SME2`)、8 Gen 3、天玑、Apple Silicon 与 x86。
> 2. 所有张量数据块与预烘焙音色 Prefix KV 均严格 **64 字节对齐**，支持 Android `AssetFileDescriptor` 零拷贝 `mmap`（Gradle `noCompress "qtts"`）。
> 3. 设备首次加载时，`voice-hal::RepackCache` 读取 `.qtts` Header 的 `model_fingerprint` 与本机 `getauxval` 探测的 `IsaTier`，按本机微内核（KleidiAI `Q4_0` Tile）在线轻量重排并原子落盘 `.repack` 缓存，后续冷启 `< 150ms` 直接 `mmap`。

---

## 1. 文件整体布局（Little-Endian）

```text
+-------------------------------------------------------------------+ 0x0000
| Fixed Header (128 bytes, Magic = "QTTS0001", CRC32 protected)     |
+-------------------------------------------------------------------+ 0x0080 (64B aligned)
| Section 1: Metadata JSON (model config, quant recipe, voices[])   |
+-------------------------------------------------------------------+ (64B aligned)
| Section 2: Pruned 45K Vocabulary & Token Remap Table              |
+-------------------------------------------------------------------+ (64B aligned)
| Section 3: Pre-baked Voice Prefix KV Index                        |
+-------------------------------------------------------------------+ (64B aligned)
| Section 4: Tensor Index Table                                     |
+-------------------------------------------------------------------+ (64B aligned)
| Section 5: 64B-Aligned Binary Payload Blobs                       |
|   - Pre-baked Prefix KV K/V buffers (per curated voice)           |
|   - Canonical Tensor payloads (TextEmb / Talker / CP / Code2Wav)  |
+-------------------------------------------------------------------+ EOF
```

---

## 2. Fixed Header（128 Bytes）

| Offset | Size | Type | Field | Description |
| :--- | :---: | :--- | :--- | :--- |
| `0` | 8 | `[u8; 8]` | `magic` | 固定 ASCII `"QTTS0001"` |
| `8` | 4 | `u32` | `version` | 格式版本号，当前为 `1` |
| `12` | 4 | `u32` | `flags` | Bit0: `SPEECH_ENCODER_STRIPPED` (1)<br>Bit1: `VOCAB_PRUNED` (2)<br>Bit2: `HAS_PREFIX_KV` (4) |
| `16` | 16 | `[u8; 16]` | `model_fingerprint` | 128-bit 模型指纹（SHA-256 截断），用作 `RepackCache` 缓存键 |
| `32` | 8 | `u64` | `metadata_offset` | Metadata JSON 段文件偏移 |
| `40` | 8 | `u64` | `metadata_len` | Metadata JSON 段字节长度 |
| `48` | 8 | `u64` | `vocab_offset` | 裁剪词表段文件偏移 |
| `56` | 8 | `u64` | `vocab_len` | 裁剪词表段字节长度 |
| `64` | 8 | `u64` | `prefix_kv_offset` | 预烘焙 Prefix KV 索引段文件偏移 |
| `72` | 8 | `u64` | `prefix_kv_len` | 预烘焙 Prefix KV 索引段字节长度 |
| `80` | 8 | `u64` | `tensor_index_offset` | Tensor 索引表文件偏移 |
| `88` | 8 | `u64` | `tensor_index_len` | Tensor 索引表字节长度 |
| `96` | 4 | `u32` | `tensor_count` | Tensor 总数 |
| `100` | 4 | `u32` | `header_crc32` | Header 前 100 字节的 IEEE CRC32 校验码 |
| `104` | 24 | `[u8; 24]` | `reserved` | 预留置零 |

---

## 3. Section 1: Metadata JSON

UTF-8 JSON 对象，作为客户端与内核的唯一元数据真相源：

```json
{
  "model_arch": "qwen3_tts",
  "model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
  "preset": "qwen3-tts-12hz-1.7b",
  "sample_rate": 24000,
  "frame_rate_hz": 12.5,
  "num_codebooks": 16,
  "model_config": { "...": "full HuggingFace config.json (optional)" },
  "architecture": {
    "talker_layers": 28,
    "talker_hidden": 2048,
    "talker_intermediate": 6144,
    "talker_heads": 16,
    "talker_kv_heads": 8,
    "cp_layers": 5,
    "cp_hidden": 1024,
    "cp_intermediate": 3072,
    "cp_steps_per_frame": 15
  },
  "quant_recipe": {
    "text_embedding": "F16",
    "talker_backbone": "Q4_0_G32",
    "talker_sensitive": "Q8_0_G32",
    "code_predictor_backbone": "Q4_0_G32",
    "code_predictor_heads": "Q8_0_G32",
    "code2wav": "F16"
  },
  "voices": [
    {
      "voice_id": "zh_narrator_calm",
      "display_name": "沉稳男旁白（悬疑 / 历史）",
      "language_tag": "zh-CN",
      "preview_text": "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。"
    }
  ]
}
```

---

## 4. Section 2: Pruned 45K Vocabulary & Remap Table

将 `Qwen3-TTS` 原始 `151,936 × 2048` Text Embedding（~622 MB）裁剪至 ~45,000 高频中/英/日/韩/标点/控制 token（~184 MB FP16，且仅 Prefill `mmap` 按页查表，常驻 RAM `< 20 MB`）：

| Offset | Size | Type | Field |
| :--- | :---: | :--- | :--- |
| `0` | 4 | `u32` | `vocab_count` (e.g. `45000`) |
| `4` | 4 | `u32` | `orig_vocab_size` (e.g. `151936`) |
| `8` | 4 | `u32` | `tokenizer_json_len` |
| `12` | 4 | `u32` | `reserved` (`0`) |
| `16` | `4 * vocab_count` | `[u32]` | `pruned_to_orig_ids`: `pruned_id -> original_qwen_token_id` |
| `16 + 4*N` | `tokenizer_json_len` | `[u8]` | 裁剪后的分词器 JSON 字节流 |

---

## 5. Section 3: Pre-baked Voice Prefix KV Index

离线预烘焙每个内置音色的 `[System + Speaker Prompt]` Talker Prefix KV Cache，运行时直接加载跳过前缀 Prefill，彻底消灭长听书音色漂移并节省 ~50% 首句 Prefill 耗时：

* Header：`voice_count: u32`, `reserved: u32`
* Repeat `voice_count` times:
  * `voice_id_len: u32`, `voice_id: [u8; voice_id_len]`
  * `num_layers: u32`（28）, `prefix_len: u32`, `num_kv_heads: u32`（8）, `head_dim: u32`（128）
  * `kv_dtype: u16`（`1 = F16`, `3 = Q8_0G32`）, `reserved: u16`
  * `k_offset: u64`, `k_len: u64`（64B 对齐，shape `[num_layers, prefix_len, num_kv_heads, head_dim]`）
  * `v_offset: u64`, `v_len: u64`（64B 对齐，shape `[num_layers, prefix_len, num_kv_heads, head_dim]`）

---

## 6. Section 4 & 5: Tensor Index 与设备无关规范化 Payload

每条 Tensor 索引记录格式：
* `name_len: u32`, `name: [u8; name_len]`
* `module: u16`：`0 = TextEmbedding`, `1 = Talker`, `2 = CodePredictor`, `3 = Code2Wav`, `4 = Other`
* `dtype: u16`：`0 = F32`, `1 = F16`, `2 = BF16`, `3 = Q8_0G32`, `4 = Q4_0G32`, `5 = Q8_ROW`
* `group_size: u16`：`0`（浮点或逐行量化）或 `32`（块量化）
* `ndim: u16`（`1..=4`）
* `shape: [u64; 4]`（2D 权重固定为 `[N, K]` 行主序）
* `data_offset: u64`（文件绝对偏移，64 字节对齐）
* `data_len: u64`

### 规范化量化 Payload 布局（与 Arm KleidiAI 零拷贝对接）
**`Q8_ROW`** 用于 `[N, K]` 线性权重，`group_size = 0`，且 `1 <= K <= 131071`（保证 int32 累加不溢出）。先存 N 个小端 FP32 正有限缩放值，紧接 N × K 个按行排列的有符号字节。解码时每行共用该行的缩放值。禁止写入平台专用交错布局。旧读取器会拒绝未知 dtype。

1. **`Q4_0G32`（`[N, K]`, `group_size = 32`）**：
   * 前段：`scales_bf16`，共 `N * (K / 32) * 2` 字节（`scale = max_signed / -8.0` 转为 BF16）。
   * 中间填充 `0` 至 **64 字节对齐**。
   * 后段：`quants_qsu4`，共 `N * (K / 2)` 字节；每字节低 4 位为 `K+0`、高 4 位为 `K+1`，无符号存储 `u = clamp(round(w / scale), -8, 7) + 8`。
   * **零拷贝红利**：该分离布局直接喂入 Arm KleidiAI `kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0`，首次加载 Repack 无需任何中间解包缓冲！
2. **`Q8_0G32`（`[N, K]`, `group_size = 32`）**：
   * 前段：`scales_bf16`，共 `N * (K / 32) * 2` 字节（`scale = max(|w|) / 127.0`）。
   * 中间填充 `0` 至 **64 字节对齐**。
   * 后段：`quants_i8`，共 `N * K` 字节有符号 `i8`。
3. **Speech Encoder 严格剥离规则**：
   * 打包器自动丢弃所有匹配 `speech_tokenizer.encoder.*`、`speaker_encoder.*`、`ecapa_tdnn.*`、`audio_encoder.*` 的张量，节省 ~350 MB 包体与运行时内存。
