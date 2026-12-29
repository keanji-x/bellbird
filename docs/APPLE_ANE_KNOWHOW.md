# Bellbird Apple Silicon / CoreML ANE 工程 Know-How 与避坑录

> **文档定位**：沉淀 Bellbird ACE Music Flash（5.12B + 293M DSpark）在 **Apple M3 Pro (`h15g`) / M4 Pro (`h16s`) / Xcode 26.1.1 / macOS 27 / iOS 18 SDK** 上历经微探针证伪、硬件分轨功耗剖析、电音根治、跨代缓存破案与 5-PR（`#352` / `#353` / `#354` / `#359` / `#362`）落地验证的全部真实经验。
> **写作纪律**：沿用 [ENGINEERING_KNOWHOW.md](ENGINEERING_KNOWHOW.md) 准则，严格区分 **反直觉系统架构规律（Part I）**、**Apple ANE 编译器静默 Bug 与数值铁律（Part II）** 与 **Rust / Xcode / iOS 工具链及运行态避坑清单（Part III）**，可直接复用于未来 VoxCPM2 / Ming 3.0 及任意生成式模型的 Apple Silicon 适配。

---

## 核心成果总览（优化前后真实对比）

| 指标（28.16s 英文人声 · 48 kHz 立体声） | 初期基线（INT8 + GPU `v128` ‖ ANE · 29 片） | 终局架构（16 槽核心纯 ANE + 纯 Rust CPU · `v256` 顺序） | 净变化 |
| :--- | :---: | :---: | :---: |
| **M3 Pro 端到端 / RTF** | `38.9–45.4 s` (`1.38–1.61`) | **Fast `26.8 s`（`RTF 0.95`）** *(10s 16-slot 实测 `12.22 s`)* | **进入实时线** |
| **M4 Pro 端到端 / RTF** | `163–338 s` *(跨代 E5RT 缓存失效)* | **Fast `19.2 s`（`RTF 0.70`） / Bal `22.3 s`（`RTF 0.87`）** | **快 `8.5×–15.2×`** |
| **峰值 SoC 功耗 (`PHPC`)** | `41.7–43.8 W`（GPU `27.8 W`） | **M3 Pro `19.9 W` / M4 Pro `14.0 W`（GPU `0.00 W`）** | **`-52% ~ -68%`** |
| **整歌 SoC 总耗能** | `610–709 J` | **M3 Pro `368 J` / M4 Pro `237 J`** | **省电 `-40% ~ -61%`** |
| **峰值 `phys_footprint`（iOS Jetsam）** | `2.03–2.11 GiB`（M4 缓存失效 `2.66 GiB`） | **`0.50–0.94 GiB`**（`cpu_stages` 混合含 Q4 Text 仍 `< 1 GiB`） | **降 `55%–76%`** |
| **活跃 ANE 槽位 / E5RT Bundle** | `28` 槽（`56` 条，M4 撞 52 墙） | **`16` 槽（`32` 个 `.bundle`，零淘汰）** | **跨代安全腹地** |
| **听感与音频质量** | 严重金属电音（DiT `< 9 dB` / Prompt `-1.8 dB`） | **录音室洁净 · 零电音**（Prompt `+22.2 dB` / DiT `+26.5 dB`） | **彻底根治** |

---

## Part I · 打破 Android / CUDA 惯性的 4 条 Apple Silicon 系统规律

### 1. 统一内存（UMA）下「全 ANE 顺序执行」全面击败「ANE ‖ GPU 异构并发」

- **惯性直觉**（来自 Android SM8750 Hexagon HTP ‖ Adreno 830 经验）：把声码器放到 GPU 与 ANE 并发可以隐藏声码器延迟、降低总墙钟。
- **Apple Silicon 实测真相**（M3 Pro AppleSMC 10 Hz 硬件分轨实测）：
  1. **GPU 声码器是电量与发热黑洞**：`vocoder_128` 走 CoreML GPU 瞬时 SoC 功耗拉升至 `30–36 W`（整歌峰值 `41.7–43.8 W`），仅 7 块声码器就吃掉 `261–273 J`（占整歌 **46%–52%** 电量）与 `+945 MiB` 内存；
  2. **UMA 带宽踩踏反噬 ANE**：27 W GPU 并发狂扫 LPDDR5 带宽，实测直接把并发运行的 `lm4_lut4_g32` 从 `5.05 ms` 拖慢到 `11.49 ms`（**`2.28×` 降速**）；
  3. **纯 ANE 顺序执行四赢**：将声码器改锁 `CPU_AND_NE` 并采用 `vocoder_256` 顺序执行（[vocoder.rs](../crates/voice-apple-coreml/src/vocoder.rs)）——注意**严禁与 LM 并发打 ANE**（否则 ANE 调度器优先大块 `vocoder` 会把小块 `lm` 饿到 `51 ms`）。消除带宽踩踏回收了 `~3–4 s` LM 耗时，最终墙钟反降 `14%–25%`、SoC 耗能降 `38%–61%`、峰值功耗直降 `41%–68%`、内存直降 `~910 MiB`；
  4. **顺带解除 iOS 后台硬限制**：iOS 严禁 App 在后台/锁屏提交 Metal GPU 命令（会直接抛出 `kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted` 崩溃）；全管线 0 GPU 调用后，后台与锁屏续播的硬件崩溃红线被彻底绕开。

### 2. 苹果 E5RT 缓存槽位是跨代隐形红线：「16 槽核心 ANE + 小图/Text 留 Rust CPU」才是甜点区

- **惯性直觉**：模型切得越细越安全，或者追求把全部子图 100% 塞进 ANE。
- **M3 Pro + M4 Pro 双机逆向实锤**：
  1. 每 1 个已编译的 CoreML ANE 函数精确占用 **2 条** `~/Library/Caches/com.apple.e5rt.e5bundlecache` 目录项（`.bundle`）；
  2. 苹果对单 App 实施未文档化的 **严格 LRU 缓存硬上限**——M3 Pro 约 **60 条（30 函数）**，M4 Pro 更严、仅约 **52 条（26 函数）**；一旦越线立刻触发 Belady 级缓存抖动，每次启动重编 `45–145 s` 且峰值内存飙至 `2.6 GiB`；
  3. **沙漏双粒度正解**：仅将真正吃带宽/算力的 **16 个稳态核心函数（32 bundle）** 留给 ANE（`music0..5.verify_8`、`dspark_draft`、`dspark_append.n4`、`head_raw.n8`、`dit0..2_a/b`、`vocoder_256`；最差尾步峰值 `22` 函数 / `44` bundle）。将 4 张小线性图（`write`/`front_cond`/`front_step`/`tail`，AMX/CPU 合计仅 `169–249 ms`）与每首歌仅跑 1 次的 24L 双文本塔（`prompt`/`lyrics`，纯 Rust `KleidiCpuBackend Q4_0G32` 实测仅 `1.60 s` / `11 W` / 0 ANE 槽）下沉至 [cpu_stages/](../crates/voice-apple-coreml/src/cpu_stages/mod.rs)。稳态牢牢锁在 **32 bundle** 安全腹地，包体再省 `~0.8 GiB`，还彻底消除了文本塔在跨代 ANE 上的 FP16 编译器 Bug。

### 3. 按物理瓶颈分模块选量化与分片（严禁一刀切 4-bit 或照搬 QNN 习惯）

- **硬件量化分水岭**：M3 Pro (`h15g`) ANE **不支持 `int4_block32`**（实测加载 `37.6 s`、延迟 `391 ms`、内存暴涨 `+938 MiB`）。必须采用苹果 ANE 原生硬件路径 **`INT8_ch`（逐通道对称 INT8）** 或 **`LUT6_g32`（6-bit `per_grouped_channel` palettization，`group=32`）**。
- **为什么 `LUT4` 在端到端被证伪**：
  - `LM` 降 `LUT4_g32` 虽单步快 `12.5%`，但 logit 分布漂移把 DSpark 投机接受率 `avg_commit` 砸低 `-15%`（几乎吃光提速），并在 Balanced 档诱发提前 EOS 与低频崩塌；
  - `dspark_draft`（`cos 0.888`）与 `dit`（`cos 0.826`）下 4-bit 均直接崩盘，且 `dspark` 在 `LUT4` 下甚至比 `LUT6` 更费电（`80.0 vs 72.0 mJ`）。
- **黄金混合精度分工**（固化于 [quant_rules.py](../tools/ace-flash/coreml/quant_rules.py)）：
  - **带宽密集主力（`music0..5` `6×4L`、`dspark_draft` 5L）** → **`LUT6_g32`**（`group=32` 比 `group=16` 省电 `22%`，`cos 0.991–0.997`，守住 DSpark `avg_commit = 2.73`）；
  - **计算密集 + 多步 ODE 误差放大（`dit0..2_a/b` `6×4L`）** → **`INT8_ch`**（比 `LUT6` 高 `+9.10 dB`，每片仅慢 `2 ms`）；
  - **KV 投影与声码器（`dspark_append`、`vocoder_256`）** → **`FP16`**；**词表头（`head_raw`/`head`）** → **`W8`**。
- **不可盲目照搬的 QNN 优化**：
  - LM 合并 `3×8L` 在 ANE 上反比 `6×4L` 慢 `+5.5%~+9.9%` 且多耗电 `13.7%`；
  - QNN 为规避 8 MB VTCM spill 做的 `6×1024 shift_conv` 在无 VTCM 硬墙的 Apple ANE 上反而慢 `2.1×`（`119 vs 56 ms`）且多吃 `7×` 内存。

### 4. 单代测试必漏跨代坑：安全包络 + 物理/逻辑分片解耦 + 两轮加载门禁

- M3 Pro 上表现正常的 **12L 文本塔**与 **8L+Refiner `dit2`**，零改动搬到 M4 Pro (`h16s`) 直接触发 E5RT 缓存失效（冷编 `115 s`、每次热启动仍重编 `28–35 s`、内存暴涨 `+1.86 GiB`）。
- **永久跨代防雷 3 件套**：
  1. **单图安全包络硬上限**（[quant_rules.py](../tools/ace-flash/coreml/quant_rules.py)）：每张 `.mlmodelc` 强制 **`≤ 4–6 层`（含 Cross-Attention `≤ 4 层`）、MIL 算子 `≤ 5,500`（`MAX_MIL_OPS_PER_SHARD = 5500`）、权重 `≤ 250 MiB`**；
  2. **物理/逻辑分片解耦**（[bundle.rs](../crates/voice-apple-coreml/src/bundle.rs)）：Runtime 透明串联 `<id>_a/_b.mlmodelc`，调整未来新芯片物理切分只需发纯数据 `.bbpack`，零业务代码改动；
  3. **跨代两轮加载门禁**（[compat_gate.py](../tools/ace-flash/coreml/compat_gate.py)）：在 ≥2 代真机对每张子图连续跑两轮，强制断言 `ANE ≥ 95%`、**第 2 次热加载 `< 500 ms` 且 `< 120 MiB`**、`cos ≥ 0.995`、`e5bundlecache` 集合增量 `≤ 32` 且 `round1 ⊆ round2`（零 LRU 淘汰）。

---

## Part II · Apple ANE 编译器静默 Bug 与数值 8 条铁律

> CoreML ANE 最危险的特征是 **静默回退与静默算错（零报错、零崩溃，却变慢 10× 或输出严重电音）**。导出阶段必须在量化后的真实 `_mil_program` 上跑自动化 MIL Linter（[ane_layers.py](../tools/ace-flash/coreml/ane_layers.py)），运行期必须通过 `MLComputePlan` 做程序化断言。

| # | 实测踩坑现象 | 实锤根因（ANE 编译器 / 硬件怪癖） | 强制解法 |
| :-: | :--- | :--- | :--- |
| **A1** | 4L DiT 跑 `655 ms`、`ANE = 0%` | 2D `nn.Linear`（`[N, C]`）触发 100% 静默 CPU 回退 | 全部线性投影改写为 **4D `[1, C, 1, N]` + `1×1 Conv2d`**（提速 `10×`，`ANE 95.7%–100%`） |
| **A2** | 4L LM 跑 `49.5 ms`、`+914 MiB`、`ANE = 0%` | 子图边界混用 FP32 与 FP16 I/O | 所有 ANE 子图边界统一 **`fp16` 4D 张量**（降至 `8.19 ms` / `+41.4 MiB` / `ANE 99.7%`） |
| **A3** | 奇数层反向 GDN `cos_ane = 0.009` 静默算错 | 4D `torch.flip`（MIL `reverse`）在 ANE 上计算错误 | 禁用 `reverse`/`flip`，一律改用静态倒序 **`torch.index_select`** |
| **A4** | `softplus` 恒偏 `+ln(2) = 0.6931` | `in_proj_a(y) + dt_bias` 后接 `abs()` 触发 ANE `conv+add+abs` 错误融合 | 禁用 MIL `abs`，改用 **`torch.maximum(a, -a)`** |
| **A5** | MIL `clip` 出现 `+Inf`；padding 噪点污染 L2-norm | 单边 `torch.clamp(min=...)` 把 FP32 `FLT_MAX` 溢出成 FP16 `+Inf`；ANE conv 在 padding 留 `~1e-3` 残噪 | 所有 `clamp` 显式给定有限 `min`/`max`；GDN `q`/`k` 显式乘 **`valid_mask`** |
| **A6** | `Prompt L3 SNR = -3.71 dB`、`24L cos = 0.234`（**电音元凶 #1**） | 当 `n == head_dim (256)` 时，冗余 2D 往返转置融合进 ANE `o_proj` 发生 2048 通道错排 | Attention 输出直接 **`.permute(0, 2, 1).reshape(1, C, 1, n)`**（修复 `+42.88 dB` 至 `47.13 dB`） |
| **A7** | `DiT 24L SNR < 9 dB` 严重金属电音（**电音元凶 #2**） | ANE 内置 `F.silu` / `torch.sigmoid` 查表精度地基差（`max_abs = 0.015`），经 GDN + 6 步 ODE 指数放大 | 禁用内置 `silu`/`sigmoid`，改用全负指数、零 FP16 溢出的 **`sigmoid_fast(x) = exp(clamp(x, -14, 0)) / (1 + exp(clamp(-max(x, -x), -14, 0)))`** 与 **`silu_fast(x) = x * sigmoid_fast(x)`**（原生 `exp` 精度 `66.21 dB`，DiT 24L 拉回 `26.47 dB`） |
| **A8** | 量化 `0/0` NaN 警告；因果 `conv1d` 掉 CPU；`.all` 爆 `5.9 GiB` | ① `1e-6` 在 FP16 下溢为 0；② `F.pad + Conv2d(groups=6144)` 掉 CPU；③ `MLComputeUnitsAll` 跨 ANE/GPU 切图复制巨额张量（Vocoder SNR 跌至 `40.8 dB`） | ① `fix_dead_zero_rows` 用 **`eps = 1e-4`**；② 长序列因果 conv1d 改 4-tap 静态移位；③ **桥接层硬拒 `MLComputeUnitsAll`**（[coreml_bridge.mm](../crates/voice-apple-coreml/objc/coreml_bridge.mm)） |
| **A9** | `F.pixel_shuffle` 在 FP16 掉 **`0% ANE`**，在 INT8 `C=4096` 发生通道错排 | CoreML MIL `depth_to_space` 在 Apple ANE 编译器上存在静默回退与大通道重排 Bug（叠加上游 5D `tile`/`repeat_interleave` 还会把单体 `vocoder_256` 激活炸到 `6.6 GiB`） | **禁用 `depth_to_space` 与 rank≥5 `tile`/`repeat_interleave`**（已在 [quant_rules.py](../tools/ace-flash/coreml/quant_rules.py) MIL Linter 与 [compat_gate.py](../tools/ace-flash/coreml/compat_gate.py) 硬拦截），一律改写为 **纯 4D 两步 `reshape + permute`**（[export_vocoder_256_ab.py](../tools/ace-flash/coreml/export_vocoder_256_ab.py)） |
| **A10** | M1 (`H13G`) `music0` Layer 3 输出暴跌至 **`15.21 dB`**（对比 M3 Pro `26.91 dB`，差 `-11.68 dB`） | M1 ANE 编译器将 rank-3 等维 **`transpose(0, 1)`**（如 `[8, 8, 256]`、`[16, 16, 128]`）与下游 3D `att * sigmoid_fast(gate)` 错误融合（零报错、静默算错） | 改写为 **纯 4D 切片 + 异维 `transpose(1, 2)`** 与 4D **`att_4d * sigmoid_fast(gate_4d)`**（M1 H13G 实测恢复 **`26.89 dB`**，0 额外输出；同步清除 `_LmShard4` GDN `prefill_16` `[16, 16, 128]` 与 `DsparkDraft` `[8, 8, 256]` 的等维 3D `transpose(0, 1)`），并在 [quant_rules.py](../tools/ace-flash/coreml/quant_rules.py) 与 [compat_gate.py](../tools/ace-flash/coreml/compat_gate.py)（按函数作用域解析 `const` perm、归一化负轴 `p % 3`）加装硬门禁 |

### 8 GB iPad Pro (M1) `vocoder_256` OOM → 纯 FP16 两片条带解码（`T=160, halo=16`）实测规律

- **问题现象**：单体 `vocoder_256.mlmodelc` 在 16/24 GB Mac 上运行顺畅，但在 **8 GB M1 iPad Pro** 上触发 `6.6 GiB` 瞬时峰值导致 Jetsam OOM。根因并非权重大小，而是 `blocks_3..7` 的高分辨率 2D 激活与 5D `tile`/`repeat_interleave` 张量驻留；**切忌盲目对声码器上 INT8/LUT6 量化**（无助于峰值激活且损失重建精度）。
- **正解架构**：保持 **100% 纯 FP16**，在 `block.2` 后精确切分为两片（[vocoder.rs](../crates/voice-apple-coreml/src/vocoder.rs) + [export_vocoder_256_ab.py](../tools/ace-flash/coreml/export_vocoder_256_ab.py)），稳态活跃槽位由 16（32 bundle）变为 **17（34 bundle）**，峰值 **23（46 bundle）**：
  - `vocoder_256_a.mlmodelc`（`bn + blocks_0..2`，`329.4 MiB`）：`[256, 128] FP16 → [2, 512, 1024, 32] FP16`；
  - `vocoder_256_b.mlmodelc`（`blocks_3..7 + out_conv`，`32.85 MiB`）：`[1, 512, T, 32] FP16 → [1, 2, T, 2048] FP16`，按精确感受野下界 `halo >= 5*2+3 = 13`（默认 `T=160, halo=16`，每声道 8 条带）做重叠条带解码并无缝拼接；`strip_steps` 由 `accel_bundle_manifest.json`（`coreml_vocoder_256`）与 `model.mil` 交叉校验，Rust 零硬编码宽度。
- **双机实测验收**：
  - **8 GB M1 iPad Pro**：`vocoder_256_a` 冷编峰值 **`599–849 MiB`** / 约 **`300 ms`**；`vocoder_256_b`（`T=160`）冷编 **`1.46 s` / `1.74 GiB`**，热态 **`251–273 ms` / `1.75 GiB`（稳压 `<= 1.8 GiB` 安全线）**；
  - **M3 Pro / 精度**：端到端声码器反比单体快 **`+6.4%`**，STFT 重建 SNR **`59.25 dB`（无损级）**。

---

## Part III · Rust / Xcode / iOS 工具链与运行态避坑清单

### 1. XCFramework & Rust 静态库打包 4 大坑（[build-ios-xcframework.sh](../scripts/build-ios-xcframework.sh)）
- **LLVM Bitcode 版本冲突**：`rustc`（LLVM 23）默认开启 LTO 会写入新版 bitcode，被 Xcode Apple LLVM 17 拒链（`Unknown attribute kind (102)`）→ 必须传 `--config 'profile.release.lto=false'`。
- **导出符号被剥空**：workspace 默认 `strip="symbols"` 会把全部 Rust `extern "C"` 导出符号剥光 → 必须传 `--config 'profile.release.strip="none"'`，并配 `nm -gU` 自动校验关键符号。
- **Deployment Target 告警**：必须显式设 `IPHONEOS_DEPLOYMENT_TARGET=18.0` / `MACOSX_DEPLOYMENT_TARGET=15.0`。
- **ObjC `+load` 隐式注册被 dead-strip**：Swift / Flutter 宿主漏配 `-ObjC` 时 `+[BellbirdAppleBackendLoader load]` 静默不执行 → 保留 0 参数幂等显式注册入口 `bellbird_register_apple_backends()`（[bellbird_apple.h](../crates/voice-ios/include/bellbird_apple.h)）双保险。

### 2. Mac 开发机 Cargo 与 Apple Clang / SIMD 差异
- **本地 `cranelift` 冲突**：若开发机 `~/.cargo/config.toml` 配置了 `codegen-backend = "cranelift"`，需显式设置 `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm`。
- **SME2 汇编与 R2 守卫**：[voice-hal/build.rs](../crates/voice-hal/build.rs) 在 `target_vendor = "apple"` 下跳过依赖 Linux `___arm_tpidr2_save` 的 SME2 汇编，保留 `base + fp16 + dotprod + i8mm` 全套 KleidiAI 加速；所有 ARM64 NEON `f32<->f16` 与 4×4 转置收口在 [quant.rs](../crates/voice-hal/src/cpu/quant.rs)（严守 R2：`voice-hal` 外 0 处 `core::arch`/`std::arch`，其中 4×4 转置让 `head_raw` unpack 提速 `19.3×`）。

### 3. 多核并行陷阱（48 核 Linux 隐藏、5 P 核 M3 Pro 秒炸）
- `ClusterThreadPool::parallel_chunks_mut(&mut slice, chunk_len, |chunk_start, sub| ...)` 传入回调的是**多块切片 `sub`**（`(chunk_end - chunk_start) * chunk_len`）而非单块。在 48 核 Linux CI 上常因每核只分到 1 块而被掩盖，到 5 P 核 M3 Pro 上立刻越界 panic。回调内必须迭代 `sub.chunks_exact_mut(stride)` 并配 2 核线程池回归测试（[text_tower.rs](../crates/voice-apple-coreml/src/cpu_stages/text_tower.rs)）。

### 4. iOS 运行态内存（Jetsam）、并发与系统接入纪律
- **惰性 Slot 分配（R8）**：[backend.rs](../crates/voice-apple-coreml/src/backend.rs) 将 4 个有状态槽改为 `[Option<Box<...>>; 4]` 按需分配，立省 `146–278 MiB` 闲置物理内存；Text Tower Q4 堆随子图生命周期释放并在 `Drop` 调用 `advise_dontneed_prefix` 回收干净页。
- **事务性状态提交 + 短锁**：写入持久化 KV / GDN 前必须校验全部有效行 FP16 有限性（DSpark 必须跳过无效 padding 尾行防误 poison）；`CoreMlModel::open` 磁盘与编译 I/O 严禁持有状态锁；FFI 层用生命周期借用 `CoreMlInput<'a>`/`CoreMlOutput<'a>` + `compile_fail` doctest 根除悬垂指针（[ffi.rs](../crates/voice-apple-coreml/src/ffi.rs)）。
- **懒编译 + 小 Batch 复用热函数**：`LazyCoreMlFn` 确保未调用分支绝不编译入 E5RT 缓存；点对点小 batch（`n=1` / `rem=1..3`）零填充复用热态 `n=8` / `n=4` 函数，实省 22 条缓存槽。
- **首次冷编与缓存运维**：App 首次下载 `.bbpack` 或 iOS 系统升级后，必须按单片串行 `open → drop` 预热防 `anecompilerd` 并发 OOM；换包先清旧 `e5bundlecache` 防 LRU 抖动；iOS 宿主必须启用自助 Entitlement `com.apple.developer.kernel.increased-memory-limit`；父 `.qtts` 打包启用 `--omit-vk-blob`（[pack_ace_qtts.py](../tools/ace-flash/npu/pack_ace_qtts.py)）直省 `345 MiB`。
- **原生拓扑与硬件准入**：[topology.rs](../crates/voice-hal/src/runtime/topology.rs) 用 `sysctlbyname`（`hw.perflevel0/1`）识别 P/E 核、[thread_pool.rs](../crates/voice-hal/src/runtime/thread_pool.rs) 映射 `pthread_set_qos_class_self_np`、热控接入 `NSProcessInfo.thermalState`；iOS 模拟器直接 `Denied`，真机经 `AllowSelfProbe("apple")` 由 [factory.rs](../crates/voice-apple-coreml/src/factory.rs) 调 `[MLModel availableComputeDevices]` 实探 ANE 后升级 `NpuCapability::apple_ane()`。

### 5. 零 `sudo` 硬件功耗验证法（AppleSMC 10 Hz 分轨）
- 在 M3 / M4 Pro 上调优时，不要只看单模块墙钟或凭感觉猜热稳态——通过用户态 IOKit 10 Hz 采样 AppleSMC 真实供电轨（`PHPC` SoC 总功耗 / `PG0C` GPU / `PP0C` CPU / `PPSC` ANE+Fabric / `PZD1` DRAM / `PSTR` 整机），**先做四态校准（Idle / 纯 ANE / 纯 GPU / 纯 CPU）确认通道物理归属**，再结合端到端积分焦耳与峰值瓦特做「速度–功耗–内存–音质」帕累托选型。
