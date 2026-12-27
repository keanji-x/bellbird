# Bellbird 端侧异构工程 Know-How 与芯片避坑录

> **文档定位**：只沉淀 Bellbird 在 **VoxCPM2 / Ming / ACE-Step** 多轮手机真机调优中用真实数据与血泪踩出来的硬核经验。
> **写作纪律**：严格区分**跨模型通用的反直觉系统原理（Part I）**、**移动 UMA 内存墙实战基建（Part II）**与**特定厂商 SDK 避坑表（Part III）**——不把常规工程常识强行包装成“反直觉”，也不把某家厂商的私有怪癖伪装成通用原理。Apple Silicon / CoreML ANE 专项踩坑与工程 Know-How 另见 [APPLE_ANE_KNOWHOW.md](APPLE_ANE_KNOWHOW.md)。

---

## Part I · 跨模型通用的反直觉异构 Know-How

以下 3 条规律在桌面 CUDA 教程与单引擎开源推理框架（如纯 CPU/纯 GPU 的 LLM 引擎）中极少提及，但对所有手机端多模态音频/生成式模型高度通用：

### 1. 移动 GPU 调优反 CUDA 直觉：「拆小 Dispatch 锁 L2」×「音频解码前直卷、后 Winograd」

- **常规直觉**：桌面 CUDA 调优的核心是合并大 batch（如 `gz=16`）减少 kernel launch 开销，且只要 Winograd 能加速 3×3 卷积就全网络替换。
- **手机真机真相**（小米 15 Adreno 830 实测，PR `#207` / `#209`）：
  1. **拆小 Dispatch 换 L2 驻留**：Winograd `F(2×2, 3×3)` 有 16 个频域位置 `p = 0..15`。一次性 `gz = 16` 派发时，16 份权重切片 `U[0..15]` 同时冲垮 Adreno 有限的 L2 Cache，全部退化成 LPDDR 随机读。反过来在 [vk_decoder_lib.cpp](../tools/ace-flash/npu/vk_decoder/vk_decoder_lib.cpp) 中**故意拆成 `for (p = 0..15)` + `gz = 1` 串行派发，前 15 趟不插 barrier（输出切片互斥），仅末尾 `p = 15` 插 1 次 barrier**，让每片 `U[p]`（64–512 KB）死锁在 L2 中命中，实测轰出 **1.83–1.92 TFLOPS FP32**。
  2. **音频多级上采样的精度-算力分割点**：音频 VAE/Decoder 前半段（`block.0..3`）分辨率低但特征动态范围大，FP16 Winograd 误差会被后续多层上采样指数级放大导致 SNR 崩盘；后半段（`block.4..7`）空间尺寸高达 `512–2048` 吞掉 85%+ 算力与显存往返。**前 4 块坚持直卷保精度、后 4 块才启用融合 Winograd（融合 bias + snake + pad / 融合 1D `F(2,3)` + `f16vec4 pixel_shuffle`，并先 round 回 FP16 再加残差对齐基线）**，同时拿到 **2.56× 端到端提速**（`4.35 s → 2.37 s`）与 **56–58 dB 无损听感 SNR**。
  3. **跨厂商防特化护栏**：上述最优调度与具体 GPU L2/subgroup 微架构强绑定，必须通过 [vk_kernel_plan.h](../tools/ace-flash/npu/vk_decoder/vk_kernel_plan.h) 按硬件能力声明式派发（Adreno FP32 自动启用 `AdrenoFastWinograd`，Mali/PowerVR/未知 GPU 自动安全降级 `PortableDirect`，并保留 `BELLBIRD_VK_KERNEL_PROFILE` 免重编译诊断开关）。

### 2. NPU + GPU 双异构流式管线：「不能首帧立播」×「未开闸后台段急切提拔消气泡」

- **常规直觉**：① 流式音频只要吐出第一块就立刻起播（最低 TTFA）；② 后台预缓冲段必须完全就绪（开闸）才能切入前台，未就绪就老实留在后台槽等。
- **手机真机真相**（PR `#164` / `#200` / `#208` / `#211`）：
  1. **离散多窗到达门控防欠载**：当 NPU 按 256 帧重叠窗批量产出特征、GPU 按 128 帧（步长 96）异步解码时，PCM 到达是锯齿阶梯状的。盲目首帧立播会在 NPU 窗口边界必然欠载断音；而拿第 1 块耗时去估 GPU 速度又因混入首窗 NPU 等待，导致 TTFA 虚高十几秒。正确解法是在 [StreamingStartGate.kt](../app/android/app/src/main/kotlin/io/bellbird/tts/music/StreamingStartGate.kt) 中剔除首窗 NPU 停顿、建立**离散多窗到达时间表**，在严格保证零欠载的前提下求解最早安全开闸点。
  2. **急切提拔（Eager Buffering Promotion）消灭 6–13 s NPU 空转气泡**：前一段自然播到 EOF 时，如果后台预缓冲段 B **已经释放 NPU**、仅剩 GPU 解码仍在等 `StreamingStartGate` 开闸（6–13 秒），让 B 死守在后台槽会卡死下一段 C 无法启动，导致整颗 NPU 白白空转 6–13 秒。打破直觉通过 [DualSlotPlaybackCoordinator.kt](../app/android/app/src/main/kotlin/io/bellbird/tts/music/DualSlotPlaybackCoordinator.kt) **将“已放 NPU 但未开闸”的 B 立刻原子提拔进前台缓冲态**，毫秒级腾空后台槽让 NPU 无缝起跑算 C，全链路流水线气泡瞬间清零。

### 3. 打破“100% 算子全上 NPU”执念：「小算子留 CPU，藏进 NPU 异步等待窗口变成 0 ms 净开销」

- **常规直觉**：既然接入了 NPU，就应该追求 100% 算子全部塞进 NPU 图，避免任何 CPU 计算。
- **手机真机真相**（PR `#186` / `#212` / `#220`）：
  1. **FastRPC 往返成本账本**：对于几十微秒级、小体量的控制或状态回滚算子（如 `ortho_inject`、GDN rollback），跨进程/核走一次 FastRPC 去 Hexagon HTP 的固定同步开销比 ARM 大核 NEON 直接算还慢，还会把静态融合图切碎。
  2. **异构重叠隐藏 CPU 延迟**：将这些微小算子留在 L0 [ops.rs](../crates/voice-hal/src/cpu/ops.rs) / [f16_kernels.rs](../crates/voice-hal/src/cpu/f16_kernels.rs)，通过 [OverlappedWorkerPool](../crates/voice-hal/src/runtime/overlapped_pool.rs) **与主 NPU 子图调用并发重叠**（worker 跑 CPU 状态更新、调用线程跑 NPU `append_kv`），CPU 计算时间被完全藏进 NPU 延迟窗口，净耗时接近 **0 ms**。
  3. **多核绑核与热墙稳态纪律**：① 绑核掩码**绝不退化为单核**（`plan_big_core_worker_masks` 强制去重后保留 ≥2 物理核，防止一次 OS 调度抢占拖死屏障）；② 带宽受限 `B=1` CPU 解码（如 Ming）封顶 4 Perf 大核 + 去忙等、NPU 协同场景优先稳态电压轨（Balanced / PerfSteady），持续吞吐远胜满血 Boost 撞热墙腰斩。

---

## Part II · 手机 UMA 统一内存「数据为中心」实战检查单

> 以下属于正统 OS 与图形学基建（非奇技淫巧），但在手机 CPU/GPU/NPU 共用同一条 LPDDR 总线时极易因疏忽多吃 300–500 MiB 物理内存并触发 LMKD 杀后台：

1. **静态生命周期 Arena + Vulkan Memory Aliasing（Checked LCM 对齐）**
   - 任何静态计算图都应按张量闭区间 `[birth, death]` 由 [vk_memory_arena.h](../tools/ace-flash/npu/vk_decoder/vk_memory_arena.h) 统一规划偏移并经 `vkBindBufferMemory` 复用同一块 `VkDeviceMemory`（对 `req.align` 与硬件 `mr.alignment` 必须用防溢出 **LCM** 而非 `max` 合并）。
   - ACE Vulkan 解码器实测将设备侧中间内存从 **`616 MiB` 压至 `378 MiB`（Winograd）/ `370 MiB`（Direct）**，直省 **~39%（238–246 MiB）** 且零性能损耗。
2. **只读文件映射上传后主动回收 Page Cache（严格防误伤匿名堆与跨页）**
   - `mmap` 文件权重拷贝到 Vulkan/NPU 设备内存后，干净文件页仍驻留在 Linux Page Cache，造成手机 RAM 里“权重双份常驻”。
   - 正确做法是经 [WeightPackage::advise_dontneed_tensor](../crates/voice-runtime/src/package.rs) 仅对**确认只读文件映射**调用 `MADV_DONTNEED` 回收 Page Cache（可立省 ~200+ MiB RSS）。
   - **两条致命红线**：① **绝不可对来源不明或匿名堆内存调用 `MADV_DONTNEED`**（Linux 会直接零填充销毁匿名堆数据）；② **必须按实际虚拟地址 `base_addr + offset` 向内对齐完整 OS 页（兼容 Android 4 KB / 16 KB 页）**，不能只对齐相对偏移——否则非页对齐的 APK `MemoryMappedFd` 会被 `madvise` 向下取整跨页波及邻近张量。
3. **跨边界搬运体检习惯**
   - 每次新增跨核/跨语言边界（NPU↔CPU、GPU↔CPU、Rust↔JNI↔Kotlin），先算清单次字节量：对几十 MB 级高频缓冲（如 33.5 MB 频谱）优先消灭无谓拷贝或走 `DirectByteBuffer` / `QnnHtpShared` / 未来 `AHardwareBuffer` 句柄传递；对控制面小数 KB 对象则严守反过度优化护栏，绝不牺牲清晰度与线程安全。

---

## Part III · 高通 QNN / ORT 私有生态避坑录（Vendor Errata）

> 以下条目属于**高通 QNN / ONNX Runtime QNN EP 的私有运行时特性与真实踩坑**，仅在维护 QNN 插件或接入新一代 Hexagon HTP 时适用，不作为通用跨厂商架构原则：

| # | 踩坑现象 / 风险 | 实锤根因 | Bellbird 强制解法 |
| :-: | :--- | :--- | :--- |
| **Q1** | 二次打开 NPU 插件或进程退出时 `SIGSEGV` | QNN / FastRPC 在进程内注册全局析构回调与线程局部状态，`dlclose` 卸载 `.so` 后回调悬空 | 加载插件强制 `dlopen(..., RTLD_NOW \| RTLD_LOCAL \| RTLD_NODELETE)` 钉死进程期驻留（[plugin_abi.rs](../crates/voice-hal/src/abi/plugin_abi.rs)） |
| **Q2** | 共享权重上下文组加载中途失败后重试，引发静默内存泄漏或崩溃 | 末尾 sibling 失败导致 `ep.stop_share_ep_contexts=1` 未确认送达，ORT 内部共享上下文池进入悬空态 | **纯 Fail-Closed**：绝不重开 Primary 重试，销毁当次会话并置进程级悬空标志阻断后续共享打开（[graph_plan.h](../plugins/voice-plugin-qnn/graph_plan.h)） |
| **Q3** | 极小会话（~31 KB `kv_pair` append）偶发 `rope_in` 数据污染 | 极小张量混用 `QnnHtpShared` 共享缓冲与 CPU 缓冲触发底层复用/对齐异常 | 对总 I/O 仅数十 KB 的轻量 append 会话**强制统一走标准 CPU I/O**，零可测开销且 100% 免疫污染（PR `#186`） |
| **Q4** | 单步偶发 HTP `NaN/Inf` 永久毒死整段音频或污染跨段前缀缓存 | 直接原地写入持久化 KV / GDN 缓存导致单步数值异常跨步扩散 | **数据库级事务提交 + RAII 回滚**：写入持久化状态前校验全部输出张量有限性；前缀回退清零 KV 尾前先备份，异常通过 `RecurrentKvTailGuard` 自动还原（[exec_recurrent.cpp](../plugins/voice-plugin-qnn/src/exec_recurrent.cpp)） |
| **Q5** | 高通不同代际芯片或未知驱动上硬走激进优化导致异常 | HTP 上下文绑定精确 `soc_model` / `hexagon_arch` / SDK 签名，且非旗舰 SoC 能力差异大 | 芯片真源统一收口至 [soc_registry.toml](../crates/voice-hal/soc_registry.toml)（新芯片一律 `detect_only` 起步），签名前强校验 `.ctx.onnx` 外部权重与顶层 `compile_options`，运行期异常一律 fail-closed 回退 Arm KleidiAI CPU |
