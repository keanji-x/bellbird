# `.qtts` Canonical Model Container Specification (`QTTS0001`, v1)

> **核心设计原则：存储格式与设备执行布局彻底解耦**
> 1. 磁盘 / APK `assets/` / `.bbpack` 中的 `.qtts` 文件**永远只存储设备无关的标准紧凑量化权重**，一份模型包通吃骁龙 8 Elite (`i8mm`)、8 Elite Gen 5 (`SME2`)、8 Gen 3、天玑、Apple Silicon 与 x86。
> 2. 所有张量数据块与可选预烘焙音色 Prefix KV 均严格 **64 字节对齐**，支持 Android `AssetFileDescriptor` 零拷贝 `mmap`（Gradle `noCompress "qtts"`）。
> 3. 设备首次加载时，`voice-hal::RepackCache` 读取 `.qtts` Header 的 `model_fingerprint` 与本机 `getauxval` 探测的 `IsaTier`，按本机微内核（KleidiAI `Q4_0` Tile）在线轻量重排并原子落盘 `.repack` 缓存，后续冷启 `< 150ms` 直接 `mmap`。
> 4. Rust 解析器 [`crates/voice-runtime/src/package.rs`](../crates/voice-runtime/src/package.rs) 与 Python 单一真源 [`tools/qtts-packer/qtts_packer/header.py`](../tools/qtts-packer/qtts_packer/header.py) 逐字节对齐本规范。

---

## 1. 文件整体布局（Little-Endian）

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

**Header 校验不变量**（Rust `package.rs` 与 Python `qtts_packer/header.py` 强制执行）：
- 空可选段（`len == 0`）的 `offset` **必须为 `0`**。
- 非空段（`len > 0`）必须 **64 字节对齐**，从 `offset >= 128` 起严格单调递增、两两不重叠，且 `offset + len <= file_size`。
- `metadata_len` 必须 `> 0` 且 `<= 1 MiB`；`tensor_count <= 65,536` 且 `tensor_count <= tensor_index_len / 60`。

---

## 2. Fixed Header（128 Bytes）

| Offset | Size | Type | Field | Description |
| :--- | :---: | :--- | :--- | :--- |
| `0` | 8 | `[u8; 8]` | `magic` | 固定 ASCII `"QTTS0001"` |
| `8` | 4 | `u32` | `version` | 格式版本号，当前为 `1` |
| `12` | 4 | `u32` | `flags` | Bit0: `ENCODER_STRIPPED` (`1`)<br>Bit1: `VOCAB_PRUNED` (`2`)<br>Bit2: `HAS_PREFIX_KV` (`4`) |
| `16` | 16 | `[u8; 16]` | `model_fingerprint` | 128-bit 模型指纹（SHA-256 前 16 字节），用作 `RepackCache` 与 ABI v3 `accel_bundle_manifest.json` 绑定键 |
| `32` | 8 | `u64` | `metadata_offset` | Metadata JSON 段文件偏移 |
| `40` | 8 | `u64` | `metadata_len` | Metadata JSON 段字节长度（`1..=1 MiB`） |
| `48` | 8 | `u64` | `vocab_offset` | 词表/分词器段文件偏移（可选） |
| `56` | 8 | `u64` | `vocab_len` | 词表段字节长度（`<= 24 MiB`） |
| `64` | 8 | `u64` | `prefix_kv_offset` | 预烘焙 Prefix KV 索引段文件偏移（可选） |
| `72` | 8 | `u64` | `prefix_kv_len` | 预烘焙 Prefix KV 索引段字节长度（`<= 4 MiB`） |
| `80` | 8 | `u64` | `tensor_index_offset` | Tensor 索引表文件偏移 |
| `88` | 8 | `u64` | `tensor_index_len` | Tensor 索引表字节长度（`<= 4 MiB`） |
| `96` | 4 | `u32` | `tensor_count` | Tensor 总数（`<= 65,536`） |
| `100` | 4 | `u32` | `header_crc32` | Header 前 100 字节的 IEEE CRC32 校验码 |
| `104` | 24 | `[u8; 24]` | `reserved` | 预留置零 |

---

## 3. Section 1: Metadata JSON 与活跃模型家族

UTF-8 JSON 对象，作为客户端与内核的唯一元数据真相源。若缺省 `model_arch`，解析器默认空字符串 `""`（不再回退至已退役的 `qwen3_tts`）。

### 当前活跃 `model_arch` 家族

| `model_arch` | 说明 | 典型打包工具 | 采样率 / 帧率 | 说明 |
| :--- | :--- | :--- | :---: | :--- |
| `voxcpm2`（及旧名 `voxcpm15`） | 主力端侧多语种 TTS 与零样本音色克隆 | `tools/qtts-packer` (`voxcpm15.py`) | `48000` Hz (`voxcpm2`) / `44100` Hz (`voxcpm15`) / `6.25` Hz | 支持 CPU / 异构 NPU 及 `npu_only` 瘦身包 |
| `ming_dense` | Ming 3.0 TTS 0.5B Dense 混合后端 | `tools/ming-export/pack.py` | `44100` Hz（服务层可重采样 `24000`） / `12.5` Hz | 24 层 LM 使用 `Q8_ROW`，含内置 IP 音色 |
| `prosody_lm` | 有声书情绪/韵律分类副模型 | `tools/qtts-packer/pack_prosody_q8.py` | `24000` Hz / `0.0` Hz | 自描述索引布局（无 `prefix_kv`，全词表恒等映射，`Q8_0_G32` 零 repack） |
| `ace_music` | ACE Music Flash 离线音乐生成 | `tools/ace-flash/npu/pack_ace_qtts.py` | `48000` Hz / `25.0` Hz | 携带 `capacity`/`frames`/`prompt_max`/`lyrics_max`/`text_budget` |

> **Full-NPU 瘦身容器 (`model_config.npu_only = true`)**  
> 在 VoxCPM2 的 Full-NPU 配置下，5 个预编译 NPU 子图已托管 `base_lm`、`residual_lm`、`feat_encoder`（含 `enc_to_lm_proj`）与 `feat_decoder`（LocDiT）。使用 [`tools/qtts-packer/prune_npu_slim.py`](../tools/qtts-packer/prune_npu_slim.py) 会剔除上述 6 组冗余 CPU 权重前缀，保留 `base_lm.embed_tokens.weight`（可选 `--quantize-embed-q8` 量化为 `Q8_0_G32`）、`audio_vae.*` 等 CPU 必需张量，写入 `model_config.npu_only = true` 与 `npu_slim_pruned_prefixes`，并重新计算 128-bit 指纹与 CRC32。

### 示例：VoxCPM2 Metadata JSON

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
      "display_name": "VoxCPM2 默认音色 (48kHz)",
      "language_tag": "zh-CN",
      "preview_text": "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。"
    }
  ]
}
```

### 示例：Ming 3.0 Dense Metadata JSON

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
      "display_name": "灵小柔",
      "language_tag": "zh-CN",
      "preview_text": "..."
    }
  ]
}
```

---

## 4. Section 2: Vocabulary & Token Remap Table（可选）

保存模型词表 JSON 与可选 token ID 重映射表（若无需裁剪词表，如 `ming_dense` 与 `prosody_lm`，则写入恒等映射 `pruned_to_orig_ids = [0, 1, ..., vocab_size - 1]`）：

| Offset | Size | Type | Field |
| :--- | :---: | :--- | :--- |
| `0` | 4 | `u32` | `vocab_count` |
| `4` | 4 | `u32` | `orig_vocab_size` |
| `8` | 4 | `u32` | `tokenizer_json_len` |
| `12` | 4 | `u32` | `reserved` (`0`) |
| `16` | `4 * vocab_count` | `[u32]` | `pruned_to_orig_ids`: `pruned_id -> original_token_id` |
| `16 + 4*N` | `tokenizer_json_len` | `[u8]` | 分词器 JSON 字节流 |

---

## 5. Section 3: Pre-baked Voice Prefix KV Index（可选）

可选预烘焙内置音色的 Prefix KV Cache，运行时直接加载跳过前缀 Prefill。不使用此机制的容器（如 `prosody_lm`、`ace_music` 或使用运行时提示词模板的模型）将 `prefix_kv_offset` 与 `prefix_kv_len` 均置 `0`。

* Header：`voice_count: u32`, `reserved: u32`
* Repeat `voice_count` times:
  * `voice_id_len: u32`, `voice_id: [u8; voice_id_len]`
  * `num_layers: u32`, `prefix_len: u32`, `num_kv_heads: u32`, `head_dim: u32`
  * `kv_dtype: u16`（`1 = F16`, `3 = Q8_0G32`）, `reserved: u16`
  * `k_offset: u64`, `k_len: u64`（64B 对齐，shape `[num_layers, prefix_len, num_kv_heads, head_dim]`）
  * `v_offset: u64`, `v_len: u64`（64B 对齐，shape `[num_layers, prefix_len, num_kv_heads, head_dim]`）

---

## 6. Section 4 & 5: Tensor Index 与设备无关规范化 Payload

每条 Tensor 索引记录固定头 56 字节 + `4 + name_len`（最小 `60` 字节）：
* `name_len: u32`, `name: [u8; name_len]`
* `module: u16`：`0 = TextEmbedding`, `1 = Talker`, `2 = CodePredictor`, `3 = Code2Wav`, `4 = Other`（历史 v1 线缆枚举值，为兼容既有 `.qtts` 包保留）
* `dtype: u16`：`0 = F32`, `1 = F16`, `2 = BF16`, `3 = Q8_0G32`, `4 = Q4_0G32`, `5 = Q8_ROW`
* `group_size: u16`：`0`（浮点或逐行量化 `Q8_ROW`）或 `32`（块量化 `Q4_0G32` / `Q8_0G32`）
* `ndim: u16`（`1..=4`）
* `shape: [u64; 4]`（2D 权重固定为 `[N, K]` 行主序）
* `data_offset: u64`（文件绝对偏移，64 字节对齐）
* `data_len: u64`

### 规范化量化 Payload 布局（与 Arm KleidiAI 零拷贝对接）

1. **`Q4_0G32`（`[N, K]`, `group_size = 32`）**：
   * 前段：`scales_bf16`，共 `N * (K / 32) * 2` 字节（`scale = max_signed / -8.0` 转为 BF16）。
   * 中间填充 `0` 至 **64 字节对齐**。
   * 后段：`quants_qsu4`，共 `N * (K / 2)` 字节；每字节低 4 位为 `K+0`、高 4 位为 `K+1`，无符号存储 `u = clamp(round(w / scale), -8, 7) + 8`。
   * 直接喂入 Arm KleidiAI `kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0`，首次加载 Repack 无需中间解包缓冲。
2. **`Q8_0G32`（`[N, K]`, `group_size = 32`）**：
   * 前段：`scales_bf16`，共 `N * (K / 32) * 2` 字节（`scale = max(|w|) / 127.0` 转为 BF16）。
   * 中间填充 `0` 至 **64 字节对齐**。
   * 后段：`quants_i8`，共 `N * K` 字节有符号 `i8`。
3. **`Q8_ROW`（`[N, K]`, `group_size = 0`）**：
   * 要求 `1 <= K <= 131071`（保证 int32 累加不溢出）。
   * 前段：`N` 个小端 FP32 正有限缩放值。
   * 后段：`N * K` 个按行排列的有符号 `i8`。禁止写入平台专用交错布局。旧读取器会拒绝未知 dtype。
4. **编码器 / 冗余权重裁剪说明**：
   * `voxcpm2` 全量包保留 `audio_vae.encoder` 以支持零样本音色克隆；Full-NPU 瘦身包通过 `prune_npu_slim.py` 剔除已由 NPU 子图托管的 `base_lm.layers.`、`base_lm.norm.`、`residual_lm.`、`feat_encoder.`、`enc_to_lm_proj.`、`feat_decoder.`。
   * 打包器共用 [`tools/qtts-packer/qtts_packer/quant.py`](../tools/qtts-packer/qtts_packer/quant.py) 中的 `quantize_q4_0_g32` / `quantize_q8_0_g32` 作为唯一量化实现。
