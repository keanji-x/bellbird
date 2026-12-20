# ACE Music Flash 端侧接入实验

本 crate 对接 Bellbird 的 `EngineRuntime`、`LoadedModel`、独占 NPU 租约、`PluginAccelBackend` 和 `CompiledSubgraph::run_guarded`。独立的 Android 命令行程序使用现有 ABI v3 插件，未链接 ORT 或 QNN。测试范围为 SM8750、V79、固定歌词与曲式前缀、单个 128 帧窗口。未接入系统 TTS 服务或 Flutter 界面。

## 执行边界

- 每组在注册时处于 Parked，持有租约期间打开图。成功或返回错误后均卸载。每个图从自己的目录读取静态描述和编译清单。仅在受控的本地试验目录使用，audit.json 和权重需来自可信导出，未实现正式的签名分发。
- 每份上下文从 audit.json 获取单个 FP32 输入和输出的名称、维度。由通用插件反射核对，张量不匹配、缺图或产生非有限值即失败。MemoryFootprint 的默认值表示本原型尚未统计内存，不能作为零内存使用的证据。
- 音乐语言模型使用 6 个 4 层分片（`music0..music5`，V79 零 VTCM spill）、循环写入和输出头（W8A16 `head`），支持 `.pf16` 权重共享 16 行预填充、插件常驻 FP16 混合状态（`ExecMode::RecurrentStateful` + 增量 KV 输出）与 CPU FP32 正交注入（同时向后兼容原单步 FP16 图布局）。8 个逻辑槽各持有单独的 KV、卷积历史与循环状态。
- 其余模型分别为提示词和歌词编码器（2×12L W4A16）、DiT（3×8L W4A16 + 分块 WY Gated DeltaNet `chunk_size=64` + 可选中间块残差缓存 `ACE_DIT_CACHE`）和拆左右声道解码器（NPU `dec_pre` + `dec_side` `B=1` `mixed_w8`/`mixed_b7u16`，或独立 Adreno Vulkan 1.2 FP16 解码器 `tools/ace-flash/npu/vk_decoder/`）。CPU 处理嵌入查表、随机采样、AB3 步进和文件操作。手机上另用原实验的 pcm 工具做逆变换及 WAV 写入。
- **独立 Vulkan 1.2 Adreno GPU 解码器**（`tools/ace-flash/npu/vk_decoder/` + `pack_decoder_vk.py`）：仅链接标准 Android NDK `libvulkan.so`（零厂商 SDK，16 KB 页对齐），使用无 LDS 合并访存 4×8 预填充零分支卷积与 2 分块精确边界复用（`TILE_T=272, HALO_T=16`），在小米 15 Adreno 830 上默认 FP32 累加模式达到 **61.30 dB** 波形 SNR（约 3.5 秒），并可与 Hexagon V79 NPU `LM+DiT` 真并发执行（实测对 NPU `LM` 干扰仅 `+0.20%`，对 `DiT` 干扰 `+1.2–4.7%`，多窗稳态下解码耗时可完全隐藏）。
- 通用 QNN 插件侧补齐了 ARMv8 Crypto 硬件 SHA-256（含便携标量回退）、NEON `all_finite`、`run_stateless` 零拷贝直绑调用方缓冲区、插件常驻 `RecurrentStateful` 混合状态执行，以及无状态图的 `.pf16.ctx.onnx` 权重共享自动分派；ABI v3 与 `crates/voice-contract/` 保持零改动。
- 运行时环境变量：`ACE_PERF_HINT=burst|sustained|balanced`（默认 `sustained`，真机压测推荐 `burst`）、`ACE_LOOP_DEPTH=2|1`（默认 `2`，完整 32 层或单循环 24 层）、`ACE_PF_CHUNK=16`、`ACE_DIT_STEPS=15|8|6`（默认 `15`）、`ACE_DIT_CACHE=0|1|2`（默认 `0`）。
- `probe` 和 `replay` 检查固定输入，`song` 使用独立采样器，依次运行 `text`、`music`、`flow`、`decode`。不能用两次自主采样的波形差异衡量推理误差。

## 复现

使用 Linux x86_64、Rust 的 aarch64-linux-android 目标、NDK r29、Python 3.11 和 uv。准备 [ACE Music Flash Q4_0](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF)，遵守原权重许可。示例提供原创歌词“末班车开过长街 / 车窗里亮起了月亮”和曲式计划的预分词输入，不含音频、生成的音乐 token 或模型权重。参考 [audio.cpp 模型实现](https://github.com/0xShug0/audio.cpp/tree/87edf55514c36b79e1fcf6e6c378134c718413d9/src/models/ace_music)。

优化后的 19 图 V79 产物（约 2.54 GB，对比原 FP16 基线 8.33 GB）可通过 `calibrate_flash.py` 采集真实激活范围后，用 `build_fast_bundle.py` 并行导出与离线编译（`--opt-mode 3`）；原 FP16 流程仍保留在 `bellbird.sh` 中。

从仓库根目录执行。prepare 只准备输入和编译图，预留数十 GiB 空间。请使用新的输出目录。本实验使用独立的 QNN EP 2.4.0 环境，与主线 VoxCPM2 的工具链分开。

```bash
set -eu
D=tools/ace-flash/npu
source "$D/window_env.sh"
N=target/ace-flash/npu
uv venv --python 3.11 "$N/venv"
uv pip install --python "$N/venv/bin/python" -r "$D/requirements.txt"
mkdir -p "$N/android"
curl -fSL https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android-qnn/1.29.0/onnxruntime-android-qnn-1.29.0.aar -o "$N/android/ort.aar"
echo "cc4cfd72a47703aee65d8e6ce7448fa7488e3fff6556f9d6d354ec1687347cfd  $N/android/ort.aar" | sha256sum -c -
unzip -oq "$N/android/ort.aar" 'headers/*' 'jni/arm64-v8a/*' -d "$N/android"
bash "$D/bellbird.sh" prepare "$ACE_GGUF"
bash "$D/bellbird.sh" build
bash "$D/bellbird.sh" run
```

运行前将 QNN_ANDROID_RUNTIME 指向 QNN 2.48.x 的 Android 运行库目录，需有 libQnnHtp.so、libQnnSystem.so、libQnnHtpV79Stub.so 和 libQnnHtpV79Skel.so。ADB_SERVER_SOCKET 应指向仅连接目标设备的 ADB 服务。run 使用独立的手机临时目录，退出后清理，结果保存在 target/bird-flash 下。

默认初始噪声由 NumPy 固定种子生成。要复现逐样本对照，prepare 前设置 ACE_NOISE 指向相同的 128 × 128 小端 FP32 初始噪声，run 前设置 ACE_BASELINE 指向含 sample.ids 和 clip.wav 的旧输出目录。测试不构成 Level 1 认证。

## 本地检查

```bash
cargo test -p model-ace
"$N/venv/bin/python" -m pytest -q "$D/test_cache.py" "$D/test_decoder.py" "$D/test_tower.py"
```
