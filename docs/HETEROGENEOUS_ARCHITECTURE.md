# Bellbird 端侧异构推理架构设计文档（ABI v3）

> **当前主线基线**：`main`（已落地 `voice_accel_plugin.h` ABI v3、封闭式 `ExecutionProfile::{CpuOnly, HybridAccel, FullAccel}`、`PatchDiffusionSolver` / `PatchEncoder` / `LmBackboneAccel` / `LmBackboneSession` Stage Trait、Rust 侧统一 CFM 扩散循环，以及可选 INT8 `Code2Wav` / `AudioVAE` 回退）
> **实证基础**：红米 K60（`SM8475` / Hexagon `v69`）与小米 15（`SM8750` / Hexagon `v79`）真机 CPU / Vulkan / QNN HTP 实测（见 Track Report 第 24、32、33、36、38–41、61–67、76–84 节）
> **设计目标**：在不破坏 `~1.7 MB` 极简纯 CPU 核心与冻结 `voice-contract` 6-API 的前提下，以**最小复杂度**打开 **CPU + NPU（5×–10× 速度、超低功耗息屏听书）** 演进空间。

---

## 1. 一句话看懂：为什么这套异构架构「其实不复杂」

很多端侧异构框架（如把 ORT、GGML、MNN、QNN 硬揉进一个壳）之所以失控，是因为试图做**通用图编译器**或**算子级（Op-by-Op）自动切图**。

Bellbird 的业务极其聚焦——离线长听 TTS。我们在 `main` 里其实已经写出了最正确的种子：[decoder.rs](../crates/voice-runtime/src/decoder.rs) 的 `StreamingDecoder<I>` 工厂模式。

本设计只是把这一种模式干净地往前推一步，**整个异构底座只有 3 个小构件**：

1. **粗粒度 Stage Trait**：已有的 `StreamingDecoder<I>` + `crates/voice-runtime/src/accel/`（`CompiledSubgraph` / `AccelBackend`）以及模型侧 `PatchDiffusionSolver` / `PatchEncoder` / `LmBackboneAccel` / `LmBackboneSession`（代表整块扩散求解、特征编码或 LM 分片，而不是单个矩阵乘；Sway / CFG-Zero* / Euler 扩散数学统一由 Rust 持有，插件只做纯单步静态张量图执行）；
2. **加载前封闭式档位决议 `ExecutionProfile`**：在 `Engine::load` 之前决定每个 Stage 跑 CPU 还是外置加速器（`CpuOnly` | `HybridAccel(AccelTarget)` | `FullAccel(AccelTarget)`），并让 CPU **跳过**已划归加速器子图的权重绑定（仅保留轻量词表嵌入 `base_lm.embed_tokens` 与标量胶水层，避免重复常驻大权重页）；
3. **6 函数纯 C-ABI 动态插件接口（`crates/voice-hal/include/voice_accel_plugin.h` ABI v3）**：通过 `dlopen` 按需加载独立 `.so`（如 `libvoice_plugin_qnn.so`），核心 `libvoice_engine.so` 永远保持零厂商 SDK 依赖、100% 纯 CPU 兜底。

---

## 2. 为什么必须走「Stage 级异构」（真实硅片证据）

在红米 K60（2022 年骁龙 8+ Gen 1 / Hexagon `v69`，拔电息屏）与小米 15（骁龙 8 Elite）上，我们用 `VoxCPM2`（2.0B，48 kHz）已经测出了决定架构边界的三条硬物理事实：

| 事实 | 真机实测数据 | 架构推论 |
| :--- | :--- | :--- |
| **1. `LocDiT` 占绝对大头，且 100% 静态无状态** | 小米 15 占生成时间 `80.5%`（`156.4 ms/patch`）；红米 K60 占 `~77%`（`~305 ms/patch`）；输入永远固定 `[m, 1024]`、无动态 KV Cache | 它是 NPU 接管的**第一优先级 Stage**，不需要在 NPU 上折腾变长 KV Cache |
| **2. 粗粒度跨界 I/O 极低，算子级跨界必死** | ABI v3 由 Rust 持有扩散循环、每步调用一次静态子图：`LocDiT B=1` 单步 float32 描述符 I/O 为 `x_in(1 KiB) + mu_in(8 KiB) + cond_in(1 KiB) + sin_t(4 KiB) + sin_dt(4 KiB) + vel_out(2 KiB) ≈ 20 KiB/步`（5 步整块约 `100 KiB`），相对单步 `200+ MB` 权重流可忽略；单次 FastRPC 延迟 ~0.5–1 ms | 必须以**整张子图单步前向**作为插件边界，绝不做逐层/逐算子跨界 |
| **3. HTP 算力/带宽形态随代际与精度分化，`batch >= 1` 按代际按需释放吞吐乘数** | **代理外推 vs 真实权重实测需严格区分**：红米 K60 Hexagon `v69` 随机权重 `W8A8` 代理图单步 ×5 粗估（Report §39/§43）为 `B=1` `43–49 ms/patch`、`B=4` 均摊 `27.6–29.9 ms/patch`（总吞吐约 `1.64×`）；**真实权重保音质 `W8A16` 实测**（Report §47/§61）中，K60 `v69` 6 步 `B=1` `sustained` **`79.6 ms/patch`**、`balanced` **`114.7 ms/patch`**（端到端 `2.37–2.92 RTF`），且 `v69` `W8A16` 在 `B=1` 已撞算力墙（`B=4` 均摊 `81.0 ms/patch`，零摊薄）；而小米 15 `v79` 真实权重 `W8A16` 6 步实测 `B=1` `sustained` **`32.6 ms/patch`**、`balanced` **`47.4 ms/patch`**（端到端 `0.47 RTF`），`Hybrid B=4` 进一步降至 `22.4–25.6 ms/patch`（端到端 `0.35–0.38 RTF`，Report §62/§80） | 接口原生支持 **`batch >= 1`**，按代际与精度特性决定走 `B=1` 或 `Hybrid B=4` |

---

## 3. 总体分层与数据流

```mermaid
flowchart TB
    App["Android App / TextToSpeechService / CLI"]
    Contract["crates/voice-contract (冻结 6-API C-ABI, 0 改动)"]
    Service["crates/voice-service (单例 / 并发准入 / 温控 / 插件目录配置)"]

    subgraph Models["13-crate 分层 (见 crates/README.md)"]
        Runtime["voice-runtime (ExecutionProfile / AccelBackend / observation)"]
        ModelCrates["voice-voxcpm · voice-ming · voice-ace"]
        Shared["voice-models · voice-tokenizer · voice-nn · voice-dsp"]
    end

    subgraph HAL["crates/voice-hal (~1.7 MB 核心内置)"]
        Topo["runtime/topology.rs (CPU 拓扑 + NpuCapability / soc_registry)"]
        PAbi["abi/plugin_abi.rs (6 函数 C-ABI v3 + dlopen 懒加载器)"]
        CPU["cpu/ (KleidiAI Q4/Q8 + W8A8 i8mm + RepackCache v3, 100% 内置兜底)"]
    end

    subgraph Plugins["可选独立插件 .so (不编进 libvoice_engine.so)"]
        QNN["libvoice_plugin_qnn.so (高通 QNN HTP v69/v73/v75/v79/v81/v85 · src/ 4 模式执行器 + cache_identity.h)"]
        LiteRT["libvoice_plugin_litert.so (plugins/voice-plugin-litert · litert:npu 试验性) / 未来可扩展: CoreML / Vulkan"]
    end

    App --> Contract --> Service --> ModelCrates
    ModelCrates --> Runtime
    ModelCrates --> Shared
    Runtime --> Topo
    Runtime --> PAbi
    Runtime --> CPU
    Runtime -. "命中时走插件" .-> PAbi
    PAbi -. "dlopen" .-> QNN
    PAbi -. "dlopen" .-> LiteRT
```

### 运行时单块错峰时序（消灭 LPDDR5 总线争抢）

```mermaid
sequenceDiagram
    participant CPU_AR as CPU 大核 (词表嵌入 / 标量胶水; Hybrid 模式另含 LM)
    participant HTP as Hexagon HTP NPU (LocDiT / LocEnc / 可选 LM 静态图)
    participant CPU_VAE as CPU 声码器线程 (AudioVAE INT8)

    Note over CPU_AR,HTP: Patch i 开始（Rust 持有 Sway / CFG-Zero* / Euler 循环，插件仅执行单步静态张量图）
    CPU_AR->>CPU_AR: base_lm + res_lm 生成 mu (8 KiB)（FullAccel 模式下 LM 分片同驻 HTP）
    CPU_AR->>HTP: solve_patches -> 逐扩散步调用 voice_accel_run_v3 (~20 KiB/步 float32 描述符)
    par HTP 执行 5 次有效 LocDiT 步（6 步整块求解合计 ~32ms XM15 v79 / ~79ms K60 v69）
        HTP->>HTP: 纯单步静态图执行，返回 vel_out (2 KiB)
    and CPU 轻量重叠解码上一块 (~25 MB 小权重)
        CPU_VAE->>CPU_VAE: AudioVAE INT8 解码 Patch i-1 -> PCM
    end
    HTP-->>CPU_AR: Rust 完成 CFG-Zero* Euler 更新得到 pred_feat (1 KiB)
    CPU_AR->>CPU_AR: LocEnc (CPU 或 HTP) 编码 pred_feat -> 推进下一步
```

---

## 4. 精确接口设计（极简、可落地、留活口）

设计哲学：**对安全与资源做硬约束，对落点、步数、批大小、内存句柄与厂商 SDK 留活口。**

### 4.1 `crates/voice-hal/src/runtime/topology.rs`：只读硬件探针 `NpuCapability`

不引入任何第三方库，仅用标准 Linux/Android 文件、`soc_registry.toml` 权威映射与系统属性只读探测：

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NpuVendor {
    #[default]
    None,
    QualcommHexagon { arch: u16 }, // e.g. 69 (8+ Gen 1), 73 (8G2), 75 (8G3), 79 (8 Elite), 81 (8 Elite Gen 5), 85 (8 Elite Gen 6 / SM8950, SM8975)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NpuCapability {
    pub vendor: NpuVendor,
    pub fast_rpc_accessible: bool, // /dev/adsprpc-smd 或 /dev/fastrpc-cdsp* 与 libcdsprpc.so 可读
    pub auth_policy: crate::soc_registry::AccelAuthPolicy, // Denied | Authoritative | AllowSelfProbe
}
```

### 4.2 `crates/voice-runtime/src/accel/mod.rs`：意图级 `PatchDiffusionSolver` Trait

**关键设计点**：
- 上层模型仅调用整块求解意图 `solve_patches`（支持 `batch >= 1`、`steps`、未来 1–2 步 MeanFlow/CFG 蒸馏零改动）；
- 扩散调度数学（Sway 时间表、`CFG-Zero*` 缩放、Euler 积分）**全部由 Rust 持有**（见 `PluginLocDiTSolver`），C++ 插件仅作为纯单步静态张量图执行器，彻底杜绝 Rust/C++ 双写数学漂移；
- 统一使用安全的宿主 `&[f32]` / `&mut [f32]` 切片传参（经 `TensorIn` / `TensorOut` 边界长度校验），不保留无调用方的空设备句柄枚举；
- 暴露 `PerfHint`，由 `runtime/thermal.rs` 的 `ThermalLevel`（`Moderate+` 自动降为 `Eco`）与 `AccelOffloadConfig::initial_perf_hint`（搭配类型化 `AccelPolicy`，见 `docs/CONFIG_ARCHITECTURE.md`）驱动（不按播放缓冲水位动态切档）。

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfHint {
    Burst,      // 首包 TTFA 突发
    #[default]
    Sustained,  // 常规连续合成
    Balanced,   // 息屏巡航（低抖动、低功耗）
    Eco,        // 温控 Moderate+ 主动降功耗
}

pub struct PatchSolveInput<'a> {
    pub batch_size: usize,         // 1 (首句秒开) 或 2..4 (听书跨句合批)
    pub patch_size: usize,
    pub feat_dim: usize,
    pub mu: &'a [f32],             // [B, mu_dim]
    pub prefix_cond: &'a [f32],    // [B, P, D]
    pub init_noise: &'a [f32],     // [B, P, D] (由宿主按 seed 确定性生成，保证跨后端可复现)
    pub steps: usize,              // e.g. 6 (未来蒸馏模型可为 1 或 2)
    pub cfg_scale: f32,
    pub use_cfg_zero_star: bool,
    pub perf_hint: PerfHint,
}

/// 与 StreamingDecoder<I> 完全对称的粗粒度静态子图契约。
pub trait PatchDiffusionSolver: Send + Sync {
    fn backend_name(&self) -> &str;        // "cpu" | "qnn-htp-v79" | ...
    fn supported_batches(&self) -> &[usize]; // e.g. &[1] 或 &[1, 4]
    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],   // [B, P, D]，返回前设备计算必须完结
        pool: &ClusterThreadPool,  // 仅 CPU 实现使用；NPU 实现忽略
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}
```

> **为什么把 `init_noise` 放在宿主生成？**
> 这样 CPU 与 HTP 在同一 `seed` 下输入**完全一致的初始高斯噪声**，才能在真机做严格的 **CPU vs HTP 逐样本 `SNR` & 盲听对照**（避免噪声 RNG 差异掩盖量化误差，吸取 Report 第 33 节的经验！）。

### 4.3 `crates/voice-runtime/src/accel/mod.rs`：封闭式执行档位（消灭笛卡尔组合爆炸） & 单份权重驻留

> **反组合爆炸原则（用户评审拍板）**：绝不暴露 `LM × LocDiT × Vocoder` 的任意笛卡尔积开关（大多数跨后端组合在物理上毫无意义，只会造出测不完的矩阵与维护灾难）。系统只维护极少数**经过硅片验证的封闭式命名执行档位 `ExecutionProfile`**：

```rust
/// 封闭式厂商无关执行档位：只收录物理合理且经真机验证的组合，拒绝无意义的笛卡尔积。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProfile {
    /// 全平台 100% 内置兜底：全部阶段运行在 CPU KleidiAI (+ 可选 INT8 声码器)。
    #[default]
    CpuOnly,
    /// 混合异构档位：CPU(LM + AudioVAE INT8) + 外置加速器(LocDiT + 可选 LocEnc)。
    HybridAccel(AccelTarget),
    /// 全加速档位：外置加速器运行 base_lm + res_lm + LocDiT + LocEnc；CPU 仅跑轻量标量胶水与单核 INT8 AudioVAE。
    FullAccel(AccelTarget),
}

impl ExecutionProfile {
    pub const fn uses_accel(&self) -> bool {
        matches!(self, Self::HybridAccel(_) | Self::FullAccel(_))
    }

    pub const fn offloads_lm(&self) -> bool {
        matches!(self, Self::FullAccel(_))
    }
}
```

**核心硬约束（避免双份大权重常驻）**：
1. `VoxCpm15Pipeline::from_container_with_open_ms(...)` 先在 `.qtts` 全部 2D Q4 张量上打开或构建 `RepackCache`（只读 `mmap` 懒加载，后续不被 CPU 绑定的分片不会触发物理页常驻），随后调用 `resolve_voxcpm_accel_bundle(...)` 决策执行档位：
   - 仅当 **同时满足** `NpuCapability` 授权通过 + 对应 `libvoice_plugin_<backend>.so` `dlopen` 成功 + `voice_accel_probe_v3` 通过 + 经 SHA-256 清单核验的 `LocDiT` 上下文图打开成功时，才选定 `HybridAccel(target)` 或 `FullAccel(target)`；
   - **可选 LM 分片失败不拖垮 `HybridAccel`**：在支持原生 `W4A16` 的目标上，若 3 个可选 LM 分片（`base_lm.p0` / `base_lm.p1` / `res_lm`）缺失、未在清单声明或打开失败，决议保持在 **`ExecutionProfile::HybridAccel(target)`**（仅 `LocDiT` 或基础插件探测失败才降级至 `ExecutionProfile::CpuOnly`）。
2. 紧接着绑定权重时：
   - 若 `profile.uses_accel()` 为 `true`：**CPU 跳过 `feat_decoder.*` 权重绑定**（`LocEnc` 命中时同样跳过 `feat_encoder.*` 绑定）；
   - 若 `profile.offloads_lm()` 为 `true`：**CPU 跳过 `base_lm.layers.*` 与 `residual_lm.layers.*` 权重绑定**，仅保留词表嵌入 `base_lm.embed_tokens.weight` 与轻量标量胶水（`FSQ` / `fusion_concat_proj` / `stop_head`），由插件独占持有设备端 LM 权重！

### 4.4 `crates/voice-hal/include/voice_accel_plugin.h`：6 函数纯 C-ABI 插件协议（ABI v3）

插件是独立动态库（如 `libvoice_plugin_qnn.so`），与核心引擎之间**不共享 Rust ABI、不共享 Allocator、不跨边界抛异常**，所有 6 个入口符号均显式带 `_v3` 后缀并由 `dladdr` 验证同 DSO 归属（防旧版符号静默混用）：

```c
// voice_accel_plugin.h (ABI v3, 内部协议，不对 App 暴露；详见 crates/voice-hal/include/voice_accel_plugin.h)
#define VOICE_ACCEL_ABI_VERSION 3u

/* Vendor-agnostic accelerator capability metadata (104 bytes, 4-byte aligned). */
typedef struct {
    uint32_t abi_version;      /* must equal VOICE_ACCEL_ABI_VERSION (3u) */
    uint32_t max_batch;        /* maximum supported batch size (>= 1) */
    uint32_t flags;            /* bitmask of VOICE_ACCEL_FLAG_* (BALANCED/ZERO_COPY/PREPARE/NATIVE_W4A16) */
    uint32_t reserved;         /* must be 0 */
    char     backend_id[24];   /* NUL-terminated ASCII id, e.g. "qnn", "litert", "vulkan" */
    char     target_tag[32];   /* NUL-terminated ASCII tag, e.g. "qnn:v79", "vulkan:adreno" */
    char     backend_name[32]; /* NUL-terminated ASCII label, e.g. "qnn-htp-v79" */
} VoiceAccelInfo;

typedef struct {
    const char*  name;
    const float* data;
    uint32_t     rank;
    uint32_t     dims[4];
} VoiceTensorIn;

typedef struct {
    const char* name;
    float*      data;          /* 宿主预分配输出缓冲，函数返回前必须写完 */
    uint32_t    rank;
    uint32_t    dims[4];
} VoiceTensorOut;

/* Subgraph open configuration (48 bytes, 4-byte aligned). */
typedef struct {
    uint32_t abi_version;       /* must equal VOICE_ACCEL_ABI_VERSION (3u) */
    uint32_t initial_perf_hint; /* VOICE_PERF_* used when creating the runtime session */
    uint32_t flags;             /* must be 0 in ABI v3 */
    uint32_t reserved;          /* must be 0 */
    char     target_tag[32];    /* NUL-terminated HAL/probe-verified target_tag (non-empty) */
} VoiceAccelOpenConfig;

/* Per-invocation static subgraph run parameters (32 bytes, 4-byte aligned).
 * Model-specific diffusion math (Sway / CFG-Zero* / Euler) lives exclusively in Rust;
 * plugins are pure single-step static tensor graph executors. */
typedef struct {
    uint32_t batch_size;        /* active batch lanes (>= 1) */
    uint32_t perf_hint;         /* VOICE_PERF_* (0=Burst, 1=Sustained, 2=Balanced, 3=Eco) */
    uint32_t seq_pos;           /* autoregressive KV sequence position (LM shards; 0 for stateless) */
    uint32_t flags;             /* must be 0 in ABI v3 */
    uint32_t reserved[4];       /* must be 0 */
} VoiceAccelRunParams;

// 1. 查询协议版本与硬件能力（显式传 HAL requested_target_tag，无副作用、失败返回非 0）
int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
);

// 2. 打开已编译/缓存的静态子图会话（绑定模型 16B 指纹 + 子图 ID + 显式配置）
int32_t voice_accel_open_v3(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,    // e.g. "voxcpm2.locdit.b1" | "voxcpm2.base_lm.p0"
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
);

// 3. 同步执行一次单步静态子图（返回前设备计算必须完结）
int32_t voice_accel_run_v3(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,   uint32_t n_in,
    const VoiceTensorOut*      outputs,  uint32_t n_out
);

// 4. 释放会话与设备内存（允许传入 NULL）
void voice_accel_close_v3(void* handle);

// 5. 获取最近一次错误详情（纯 ASCII 诊断）
const char* voice_accel_last_error_v3(void* handle);

// 6. 可选：从规范化校准/导出产物在设备端构建缓存（仅当设置 VOICE_ACCEL_FLAG_PREPARE 时必须导出）
int32_t voice_accel_prepare_cache_v3(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
);
```

> **为什么只用这 6 个函数？**
> - 今天用 `ORT-QNN` 写个 150 行验证插件能跑；
> - 明天把插件内部换成**纯 QNN C API**（砍掉 24 MB ORT + ~400 MB ORT 内存，只留 `15.6 MB` HTP 运行时），核心 Rust **一行代码都不用改**；
> - 后天做联发科 `NeuroPilot` 或苹果 `CoreML` 插件，还是这 6 个函数！

---

## 5. 资产与缓存体系：`.qtts` 单一真相源 + 零投毒

当前各派生缓存由对应模块各自管理（`crates/voice-hal/src/cpu/repack.rs` 的 `QRPK0003` 与 `plugins/voice-plugin-qnn/cache_identity.h` 的 `accel_bundle_manifest.json` 校验）；QNN 插件自身已按 4 种执行器模式模块化拆至 `plugins/voice-plugin-qnn/src/`（`exec_stateless.cpp`、`exec_kv.cpp`、`exec_recurrent.cpp`、`exec_kv_pair.cpp`）：

```text
<cache_dir>/
  ├── <fp>_arm_i8mm_v3.repack                            # CPU KleidiAI 2D Q4 权重缓存（QRPK0003, <fp>_<isa>_v3.repack，只读 mmap 按需缺页）
  └── accel/qnn/gen_<stamp>/                             # Android 预编译加速资产（fail-closed 隔离目录）
        ├── accel_bundle_manifest.json                   # model_fp + target_tag + runtime_abi=3 + 全文件 SHA-256
        ├── voxcpm2.*.ctx.onnx                           # 离线预编译 QNN Context 壳（ir_version <= 10）
        └── voxcpm2.*.ctx_qnn.bin                        # 权重共享外部上下文二进制（若 embed_mode=0）
```

> 注：Android 端禁用在线 `.onnx` 编译与缓存重建，只加载经 `accel_bundle_manifest.json` 校验的预编译上下文；非 Android CLI 仅在显式设置 `VOICE_QNN_ALLOW_ONLINE_COMPILE=1` 时才允许从源 `.onnx` 构建 `<fp>_<sg>_v<arch>_<graph_id16>_v3.qnnctx`。

**三条硬规则**：
1. `.qtts` 永远不包含任何芯片专属二进制（保持跨设备便携）；
2. 所有派生缓存均强绑定 `model_fingerprint (16B SHA-256 内容摘要)` + 目标架构 + schema 版本，且采用 **唯一临时名 + 原子 `rename`**，杜绝换权重投毒与多进程并发踩踏；
3. **APK 包体控制**：
   - 基础纯 CPU 核心 `libvoice_engine.so` 约 **`~1.7 MB`**（全机型通用，0 厂商 SDK 依赖）；
   - 高通 HTP 插件（`libvoice_plugin_qnn.so` + `libQnnHtp.so` + `libQnnSystem.so` + 对应代际 `VxxStub/Skel`）作为**独立可选组件**按架构桶分发，不把 80 MB `libQnnHtpPrepare.so` 塞进普通用户安装包！

---

## 6. 故障隔离、息屏功耗与验收门禁

### 6.1 确定性失败矩阵（绝不静默降质、绝不崩溃）

| 故障场景 | 处理策略 | 用户感知 |
| :--- | :--- | :--- |
| 非高通设备 / 缺插件 `.so` / SELinux 拒绝 / 未通过清单同步 | `resolve_voxcpm_accel_bundle` 启动期判为 `CpuOnly`，加载全量 CPU 权重 | 零感知，走纯 CPU 路径 |
| 预编译图清单或 SHA-256 校验失败 / 截断 / 损坏 | Android 端 `EngineBridge.kt` **fail-closed 切至独立空 `cpu_fallback` 目录使原生层降级 `CpuOnly`**（若原生层仅可选 LM 分片打开失败则保持 `HybridAccel`；不在线重建缓存）；**若 `cpu_fallback` 隔离目录自身也无法安全创建/清理，则中止初始化（返回 `false` 并记录 `lastInitError`）而非带着脏目录冒险运行**；非 Android CLI 仅在 `VOICE_QNN_ALLOW_ONLINE_COMPILE=1` 时走源图缓存构建 | 零崩溃 / 绝不误用脏图 |
| 推理中途 `CancelToken` 触发 | `LocDiT` 块边界或步边界检查取消，立即中止释放 | 毫秒级响应切章/暂停 |
| NPU 返回错误 / 超时 / `NaN` 输出 | **当前流明确报错终止**（不在有状态流半途脏切换），同时毒化 `AccelBackendHealth`，下次请求自动重建回 CPU | 不出爆音、不卡死 |
| 息屏长听与发热（`ThermalLevel >= Moderate`） | VoxCPM2 HTP 稳态默认采用 `PerfHint::Balanced`（可由 `AccelOffloadConfig::initial_perf_hint` 覆盖）；温控进入 `Moderate+` 时由 `PerfHint::from_thermal` 自动降至 `PerfHint::Eco` | K60 实测 `Balanced` 30/30 轮 **0 尖峰**、`+0.0°C` |

### 6.2 统一验收门禁（复用 `main` 的 `bench-stage`）
* 新增 `voice-cli bench-stage --stage locdit --qtts <vox2.qtts> [--plugin-dir <dir>]`：固定输入、固定噪声 `seed`、输出与现有 `bench-stage` 完全一致的 JSON（`p50_ms`、`p95_ms`、`first_call_ms`、`checksum`、`peak_rss_mb`）；
* **上线红线**（真权重实测）：
  1. 端到端 CPU vs CPU+HTP 波形 **`SNR ≥ 22 dB`**（理想 `≥ 25 dB`）；
  2. `tools/eval-bench` 32 条语料 **SenseVoice 零脑补盲听 `DEL` / `PINYIN_SER` 不劣化**；
  3. 拔电息屏 30 分钟连续听书 **0 崩溃、0 内存增长、电池温升可控**。

---

## 7. v1 坚决不做清单（Anti-Overengineering Non-Goals）

为了确保架构始终像现在的 `main` 一样干净、易懂、好维护，**以下事项明确划出 v1 范围**：
- ❌ **不做** 算子级（Op-by-Op）自动切图或通用 IR 编译器；
- ❌ **不做** 多异构设备间（CPU/GPU/NPU）动态工作窃取调度器；
- ❌ **不做** 运行时把 80 MB `libQnnHtpPrepare.so` 静态打进主 APK；
- ❌ **不做** 异步非阻塞设备执行队列（v1 坚持 Stage 返回前同步完结，消灭异步悬垂指针与复杂生命周期）；
- ❌ **不做** 多厂商插件同步开工（v1 只做 **Qualcomm QNN HTP** 一家并打穿真机实测，其余厂商等接口经真机验证后再按需扩展）。

---

## 8. 历史演进路线与落地状态（源自 `a6ce84d` 规划）

| 阶段 | 核心交付 | 当前状态与说明 |
| :--- | :--- | :--- |
| **Phase A · 最小抽象底座** | 建立 `crates/voice-runtime/src/accel/`（`ExecutionProfile` / `CompiledSubgraph` / `AccelBackend`）、模型侧 Stage Trait、`hal/abi/plugin_abi.rs`（ABI v3）+ `NpuCapability`，并合入干净版 `VoxCPM2` | **✅ 已落地主线**（早期草稿 `runtime/subgraph.rs`、`runtime/planner.rs` / `runtime/cache.rs` 已收敛进 `crates/voice-runtime/src/accel/`） |
| **Phase B · 真权重端到端与 Full-NPU** | 真权重校准导出 `LocDiT` / `LocEnc` / `LM` 分片，完成 K60（`v69` `HybridAccel`）与小米 15（`v79` `FullAccel` + 权重共享 `m=16` Prefill）端到端实听与 SenseVoice 盲测 | **✅ 已落地主线**（最终选定 `W8A16` 守住 `LocDiT` 音质、离线按架构桶预编译 + `accel_bundle_manifest.json` 校验交付） |
| **Phase C · 去 ORT 纯 QNN C API（远期可选）** | 如需进一步压缩运行库体积与 RSS，可在不改 ABI v3 的前提下将插件内部由 ORT-QNN 切换为纯 QNN C API | **⏳ 留待后续按需评估** |

### 当前多模型与多后端落地索引

- **Ming 3.0 TTS（20 子图卸载）**：`crates/voice-ming/` 支持 QNN HTP 20 子图（`ming.dit`、`ming.feedback`、6 段 AudioVAE、6 段 prefill、6 段 decode，`build/profiles/_ming_qnn.toml`）与实验性 LiteRT 20 子图（`build/profiles/ming-litert-npu.toml`）。
- **ACE Music Flash（双声码器后端）**：`crates/voice-ace/` 通过 18 子图 varlen HTP（`build/profiles/_ace_qnn.toml`）运行编曲/DiT，声码器同时支持 **V79 NPU FP16 声码器**（All-NPU 低功耗电台，`#235`/`#240`）与独立 16 KB 对齐 **Vulkan 256f 声码器**（`tools/ace-flash/npu/vk_decoder/`，`#234`，经 `voice_hal::plugin_abi::NativeLibrary` 加载）。
- **LiteRT ABI v3 插件（实验性）**：`plugins/voice-plugin-litert/` 实现同一 ABI v3 6 函数契约，面向 MediaTek Dimensity / Google Tensor（`litert:npu`），与 QNN 共用 `plugins/common/cache_identity.h`。

---

## 9. 历史设计决策归档（已拍板）

以下为 Phase A 启动前的 3 项关键取舍，现已由真机实测闭环并固化进主线：
1. **量化精度**：已实测选定 `LocDiT V2` 坚持 **`W8A16`**（`W8A8` 可闻高频量化沙哑底噪），`LocEnc` 与 `LM` 逐通道 `W4/W8A16`；
2. **上下文二进制生成方式**：正式分发已选定**方案 A（x86_64 离线按 Hexagon 架构桶预编译 + SHA-256 清单随包交付，Android 禁用在线编图）**；非 Android CLI 保留 `VOICE_QNN_ALLOW_ONLINE_COMPILE=1` 开发入口；
3. **演进主线**：Phase A / B 与 Full-NPU 已合入 `main` 并升级至 ABI v3。
