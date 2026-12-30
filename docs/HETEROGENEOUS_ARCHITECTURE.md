# Bellbird On-Device Heterogeneous Inference Architecture (ABI v3) <a name="bellbird-&#x7AEF;&#x4FA7;&#x5F02;&#x6784;&#x63A8;&#x7406;&#x67B6;&#x6784;&#x8BBE;&#x8BA1;&#x6587;&#x6863;abi-v3"></a>

> **Current mainline baseline**: `main` (`voice_accel_plugin.h` ABI v3, closed `ExecutionProfile::{CpuOnly, HybridAccel, FullAccel}`, `PatchDiffusionSolver` / `PatchEncoder` / `LmBackboneAccel` / `LmBackboneSession` stage traits, Rust-owned unified CFM diffusion loop, and optional INT8 `Code2Wav` / `AudioVAE` fallback)
> **Empirical basis**: Real-device CPU / Vulkan / QNN HTP measurements on Redmi K60 (`SM8475` / Hexagon `v69`) and Xiaomi 15 (`SM8750` / Hexagon `v79`) (see Track Report §§24, 32, 33, 36, 38–41, 61–67, 76–84)
> **Design goal**: Unlock **CPU + NPU (`5×–10×` speedup, ultra-low-power screen-off audiobook listening)** with **minimum complexity**, without breaking the `~1.7 MB` minimal CPU-only core or the frozen 6-API `voice-contract`.

---

## 1. The Short Version: Why This Heterogeneous Architecture Isn't Actually Complicated <a name="1-&#x4E00;&#x53E5;&#x8BDD;&#x770B;&#x61C2;&#x4E3A;&#x4EC0;&#x4E48;&#x8FD9;&#x5957;&#x5F02;&#x6784;&#x67B6;&#x6784;&#x5176;&#x5B9E;&#x4E0D;&#x590D;&#x6742;"></a>

Many on-device heterogeneous frameworks (jamming ORT, GGML, MNN, and QNN into one shell) spiral out of control because they try to build a **general-purpose graph compiler** or **op-by-op automatic partitioning**.

Bellbird's workload is laser-focused—offline long-form TTS. We already planted the right seed on `main`: the `StreamingDecoder<I>` factory pattern in [decoder.rs](../crates/voice-runtime/src/decoder.rs).

This design simply pushes that one pattern one clean step forward. **The entire heterogeneous foundation consists of just 3 small building blocks**:

1. **Coarse-grained Stage traits**: Existing `StreamingDecoder<I>` + `crates/voice-runtime/src/accel/` (`CompiledSubgraph` / `AccelBackend`), plus model-side `PatchDiffusionSolver` / `PatchEncoder` / `LmBackboneAccel` / `LmBackboneSession` (representing an entire diffusion solve, feature encoder, or LM shard—never an individual matmul; Rust exclusively owns Sway / CFG-Zero* / Euler diffusion math, while plugins only execute pure single-step static tensor graphs);
2. **Pre-load closed profile resolution `ExecutionProfile`**: Before `Engine::load`, decide whether each Stage runs on CPU or an external accelerator (`CpuOnly` | `HybridAccel(AccelTarget)` | `FullAccel(AccelTarget)`), and have the CPU **skip** binding weights assigned to accelerator subgraphs (retaining only the lightweight embedding table `base_lm.embed_tokens` and scalar glue layers so large weight pages are never duplicated in RAM);
3. **6-function pure C-ABI dynamic plugin interface (`crates/voice-hal/include/voice_accel_plugin.h` ABI v3)**: Lazily `dlopen` standalone `.so` libraries (e.g., `libvoice_plugin_qnn.so`), keeping the core `libvoice_engine.so` forever free of vendor SDK dependencies with 100% pure-CPU fallback.

---

## 2. Why Stage-Level Heterogeneity Is Mandatory (Real Silicon Evidence) <a name="2-&#x4E3A;&#x4EC0;&#x4E48;&#x5FC5;&#x987B;&#x8D70;stage-&#x7EA7;&#x5F02;&#x6784;&#x771F;&#x5B9E;&#x7845;&#x7247;&#x8BC1;&#x636E;"></a>

On Redmi K60 (2022 Snapdragon 8+ Gen 1 / Hexagon `v69`, unplugged screen-off) and Xiaomi 15 (Snapdragon 8 Elite), running `VoxCPM2` (2.0B, 48 kHz) revealed three hard physical facts that define the architecture boundary:

| Fact | Real-device measurement | Architectural implication |
| :--- | :--- | :--- |
| **1. `LocDiT` dominates runtime and is 100% static & stateless** | Xiaomi 15: `80.5%` of generation time (`156.4 ms/patch`); Redmi K60: `~77%` (`~305 ms/patch`); fixed `[m, 1024]` inputs, no dynamic KV cache | First-priority Stage for NPU offload—no variable-length KV cache wrestling on NPU |
| **2. Coarse-grained boundary I/O is tiny; op-level crossing is fatal** | In ABI v3, Rust owns the diffusion loop and calls a static subgraph once per step: `LocDiT B=1` single-step float32 descriptor I/O is `x_in(1 KiB) + mu_in(8 KiB) + cond_in(1 KiB) + sin_t(4 KiB) + sin_dt(4 KiB) + vel_out(2 KiB) ≈ 20 KiB/step` (`~100 KiB` for a 5-step patch), negligible next to `200+ MB` weight streaming; single FastRPC round-trip is ~0.5–1 ms | Plugin boundary must be a **whole-subgraph single-step forward pass**, never per-layer or per-op |
| **3. HTP compute/bandwidth profile diverges by generation & precision; `batch >= 1` unlocks throughput multipliers where applicable** | **Proxy extrapolation vs real weights must be strictly separated**: On Redmi K60 Hexagon `v69`, random-weight `W8A8` proxy single-step ×5 rough estimates (Report §39/§43) gave `B=1` `43–49 ms/patch` and `B=4` amortized `27.6–29.9 ms/patch` (`~1.64×` total throughput); in **real-weight audio-preserving `W8A16` measurements** (Report §47/§61), K60 `v69` 6-step `B=1` measured **`79.6 ms/patch`** `sustained` and **`114.7 ms/patch`** `balanced` (end-to-end `2.37–2.92 RTF`), and `v69` `W8A16` is already compute-bound at `B=1` (`B=4` amortized `81.0 ms/patch`, zero gain); whereas Xiaomi 15 `v79` real-weight `W8A16` 6-step measured `B=1` **`32.6 ms/patch`** `sustained` and **`47.4 ms/patch`** `balanced` (end-to-end `0.47 RTF`), and `Hybrid B=4` drops further to `22.4–25.6 ms/patch` (end-to-end `0.35–0.38 RTF`, Report §62/§80) | Interface natively supports **`batch >= 1`**, selecting `B=1` or `Hybrid B=4` based on silicon generation and precision traits |

---

## 3. Overall Layering & Data Flow <a name="3-&#x603B;&#x4F53;&#x5206;&#x5C42;&#x4E0E;&#x6570;&#x636E;&#x6D41;"></a>

```mermaid
flowchart TB
    App["Android App / TextToSpeechService / CLI"]
    Contract["crates/voice-contract (frozen 6-API C-ABI, 0 changes)"]
    Service["crates/voice-service (singleton / admission / thermals / plugin dir config)"]

    subgraph Models["13-crate layering (see crates/README.md)"]
        Runtime["voice-runtime (ExecutionProfile / AccelBackend / observation)"]
        ModelCrates["voice-voxcpm · voice-ming · voice-ace"]
        Shared["voice-models · voice-tokenizer · voice-nn · voice-dsp"]
    end

    subgraph HAL["crates/voice-hal (~1.7 MB core built-in)"]
        Topo["runtime/topology.rs (CPU topology + NpuCapability / soc_registry)"]
        PAbi["abi/plugin_abi.rs (6-function C-ABI v3 + lazy dlopen loader)"]
        CPU["cpu/ (KleidiAI Q4/Q8 + W8A8 i8mm + RepackCache v3, 100% built-in fallback)"]
    end

    subgraph Plugins["Optional standalone plugin .so (not linked into libvoice_engine.so)"]
        QNN["libvoice_plugin_qnn.so (Qualcomm QNN HTP v69/v73/v75/v79/v81/v85 · src/ 4-mode executors + cache_identity.h)"]
        LiteRT["libvoice_plugin_litert.so (plugins/voice-plugin-litert · litert:npu experimental) / Future: CoreML / Vulkan"]
    end

    App --> Contract --> Service --> ModelCrates
    ModelCrates --> Runtime
    ModelCrates --> Shared
    Runtime --> Topo
    Runtime --> PAbi
    Runtime --> CPU
    Runtime -. "plugin hit" .-> PAbi
    PAbi -. "dlopen" .-> QNN
    PAbi -. "dlopen" .-> LiteRT
```

### Runtime Per-Patch Staggered Timeline (Eliminating LPDDR5 Bus Contention) <a name="&#x8FD0;&#x884C;&#x65F6;&#x5355;&#x5757;&#x9519;&#x5CF0;&#x65F6;&#x5E8F;&#x6D88;&#x706D;-lpddr5-&#x603B;&#x7EBF;&#x4E89;&#x62A2;"></a>

```mermaid
sequenceDiagram
    participant CPU_AR as CPU big cores (embed_tokens / scalar glue, plus LM in Hybrid mode)
    participant HTP as Hexagon HTP NPU (LocDiT / LocEnc / optional LM static graphs)
    participant CPU_VAE as CPU vocoder thread (AudioVAE INT8)

    Note over CPU_AR,HTP: Patch i starts (Rust owns Sway / CFG-Zero* / Euler loop, plugin runs single-step static tensor graph only)
    CPU_AR->>CPU_AR: base_lm + res_lm emit mu (8 KiB) (LM shards stay on HTP in FullAccel mode)
    CPU_AR->>HTP: solve_patches -> per-step voice_accel_run_v3 (~20 KiB/step float32 descriptors)
    par HTP runs 5 effective LocDiT steps (6-step solve ~32ms XM15 v79 / ~79ms K60 v69)
        HTP->>HTP: Pure single-step static graph exec, returns vel_out (2 KiB)
    and CPU lightly overlaps decoding the previous patch (~25 MB small weights)
        CPU_VAE->>CPU_VAE: AudioVAE INT8 decodes Patch i-1 -> PCM
    end
    HTP-->>CPU_AR: Rust completes CFG-Zero* Euler update to yield pred_feat (1 KiB)
    CPU_AR->>CPU_AR: LocEnc (CPU or HTP) encodes pred_feat -> advance to next step
```

---

## 4. Exact Interface Design (Minimal, Shippable, Extensible) <a name="4-&#x7CBE;&#x786E;&#x63A5;&#x53E3;&#x8BBE;&#x8BA1;&#x6781;&#x7B80;&#x53EF;&#x843D;&#x5730;&#x7559;&#x6D3B;&#x53E3;"></a>

Design philosophy: **Hard constraints on safety and resources; open hooks for placement, step count, batch size, memory handles, and vendor SDKs.**

### 4.1 `crates/voice-hal/src/runtime/topology.rs`: Read-Only Hardware Probe `NpuCapability` <a name="41-cratesvoice-halsrcruntimetopologyrs&#x53EA;&#x8BFB;&#x786C;&#x4EF6;&#x63A2;&#x9488;-npucapability"></a>

Introduces zero third-party dependencies, probing read-only using standard Linux/Android files, authoritative `soc_registry.toml` mappings, and system properties:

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
    pub fast_rpc_accessible: bool, // /dev/adsprpc-smd or /dev/fastrpc-cdsp* and libcdsprpc.so readable
    pub auth_policy: crate::soc_registry::AccelAuthPolicy, // Denied | Authoritative | AllowSelfProbe
}
```

### 4.2 `crates/voice-runtime/src/accel/mod.rs`: Intent-Level `PatchDiffusionSolver` Trait <a name="42-cratesvoice-runtimesrcaccelmodrs&#x610F;&#x56FE;&#x7EA7;-patchdiffusionsolver-trait"></a>

**Key design points**:
- Upper-level models call only the whole-patch solve intent `solve_patches` (supporting `batch >= 1`, `steps`, and future 1–2 step MeanFlow/CFG distillation with zero changes);
- Diffusion schedule math (Sway schedule, `CFG-Zero*` scaling, Euler integration) is **owned exclusively by Rust** (see `PluginLocDiTSolver`); C++ plugins act strictly as pure single-step static tensor graph executors, eliminating Rust/C++ math drift;
- Passes data exclusively via safe host `&[f32]` / `&mut [f32]` slices (length-validated at the `TensorIn` / `TensorOut` boundary), keeping no unused empty device-handle enums;
- Exposes `PerfHint`, driven by `runtime/thermal.rs`'s `ThermalLevel` (`Moderate+` automatically drops to `Eco`) and `AccelOffloadConfig::initial_perf_hint` (paired with typed `AccelPolicy`; see `docs/CONFIG_ARCHITECTURE.md`)—never switching dynamically by playback buffer watermark.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfHint {
    Burst,      // First-packet TTFA burst
    #[default]
    Sustained,  // Steady continuous synthesis
    Balanced,   // Screen-off cruise (low jitter, low power)
    Eco,        // Active throttle on ThermalLevel Moderate+
}

pub struct PatchSolveInput<'a> {
    pub batch_size: usize,         // 1 (instant first sentence) or 2..4 (cross-sentence batching for audiobooks)
    pub patch_size: usize,
    pub feat_dim: usize,
    pub mu: &'a [f32],             // [B, mu_dim]
    pub prefix_cond: &'a [f32],    // [B, P, D]
    pub init_noise: &'a [f32],     // [B, P, D] (deterministically generated on host from seed for cross-backend reproducibility)
    pub steps: usize,              // e.g. 6 (1 or 2 for future distilled models)
    pub cfg_scale: f32,
    pub use_cfg_zero_star: bool,
    pub perf_hint: PerfHint,
}

/// Coarse-grained static subgraph contract symmetric with StreamingDecoder<I>.
pub trait PatchDiffusionSolver: Send + Sync {
    fn backend_name(&self) -> &str;        // "cpu" | "qnn-htp-v79" | ...
    fn supported_batches(&self) -> &[usize]; // e.g. &[1] or &[1, 4]
    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],   // [B, P, D]; device compute must finish before returning
        pool: &ClusterThreadPool,  // Used only by CPU impl; ignored by NPU impls
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}
```

> **Why generate `init_noise` on the host?**
> That way CPU and HTP receive the **exact same initial Gaussian noise** for a given `seed`, enabling strict **per-sample CPU vs HTP `SNR` and blind listening comparisons** on real devices (so RNG drift never masks quantization error—a lesson from Report §33!).

### 4.3 `crates/voice-runtime/src/accel/mod.rs`: Closed Execution Profiles (No Cartesian Explosion) & Single-Copy Weight Residency <a name="43-cratesvoice-runtimesrcaccelmodrs&#x5C01;&#x95ED;&#x5F0F;&#x6267;&#x884C;&#x6863;&#x4F4D;&#x6D88;&#x706D;&#x7B1B;&#x5361;&#x5C14;&#x7EC4;&#x5408;&#x7206;&#x70B8;--&#x5355;&#x4EFD;&#x6743;&#x91CD;&#x9A7B;&#x7559;"></a>

> **Anti-combinatorial-explosion rule (approved in design review)**: Never expose arbitrary Cartesian switches across `LM × LocDiT × Vocoder` (most cross-backend combinations make zero physical sense and create an untestable maintenance matrix). The system maintains only a tiny set of **silicon-validated closed named profiles `ExecutionProfile`**:

```rust
/// Closed vendor-agnostic execution profile: includes only physically sensible, device-validated combinations; rejects meaningless Cartesian products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProfile {
    /// 100% built-in universal fallback: all stages run on CPU KleidiAI (+ optional INT8 vocoder).
    #[default]
    CpuOnly,
    /// Hybrid heterogeneous profile: CPU (LM + AudioVAE INT8) + external accelerator (LocDiT + optional LocEnc).
    HybridAccel(AccelTarget),
    /// Full-accelerator profile: external accelerator runs base_lm + res_lm + LocDiT + LocEnc; CPU runs only lightweight scalar glue and single-core INT8 AudioVAE.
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

**Core hard constraints (preventing double-resident large weights)**:
1. `VoxCpm15Pipeline::from_container_with_open_ms(...)` first opens or builds `RepackCache` over all 2D Q4 tensors in `.qtts` (read-only lazy `mmap`; shards not subsequently bound by CPU never fault physical pages in), then calls `resolve_voxcpm_accel_bundle(...)` to pick the execution profile:
   - Selects `HybridAccel(target)` or `FullAccel(target)` only when **all** hold: `NpuCapability` authorization passes + corresponding `libvoice_plugin_<backend>.so` `dlopen` succeeds + `voice_accel_probe_v3` passes + the SHA-256 manifest-verified `LocDiT` context graph opens cleanly;
   - **Optional LM shard failure never drags down `HybridAccel`**: On targets supporting native `W4A16`, if the 3 optional LM shards (`base_lm.p0` / `base_lm.p1` / `res_lm`) are missing, unlisted in the manifest, or fail to open, resolution stays at **`ExecutionProfile::HybridAccel(target)`** (only a `LocDiT` or base plugin probe failure drops back to `ExecutionProfile::CpuOnly`).
2. Immediately afterward, during weight binding:
   - If `profile.uses_accel()` is `true`: **CPU skips binding `feat_decoder.*` weights** (and skips `feat_encoder.*` when `LocEnc` hits);
   - If `profile.offloads_lm()` is `true`: **CPU skips binding `base_lm.layers.*` and `residual_lm.layers.*` weights**, retaining only `base_lm.embed_tokens.weight` and lightweight scalar glue (`FSQ` / `fusion_concat_proj` / `stop_head`), leaving device-side LM weights exclusively to the plugin!

### 4.4 `crates/voice-hal/include/voice_accel_plugin.h`: 6-Function Pure C-ABI Plugin Protocol (ABI v3) <a name="44-cratesvoice-halincludevoice_accel_pluginh6-&#x51FD;&#x6570;&#x7EAF;-c-abi-&#x63D2;&#x4EF6;&#x534F;&#x8BAE;abi-v3"></a>

Plugins are standalone dynamic libraries (e.g., `libvoice_plugin_qnn.so`) that share **no Rust ABI, no allocator, and no cross-boundary exceptions** with the core engine. All 6 entry symbols explicitly carry the `_v3` suffix and are verified via `dladdr` to belong to the same DSO (preventing silent mixing of older symbols):

```c
// voice_accel_plugin.h (ABI v3, internal protocol, never exposed to App; see crates/voice-hal/include/voice_accel_plugin.h)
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
    float*      data;          /* host-preallocated output buffer; must be filled before return */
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

// 1. Query protocol version and hardware capability (explicit HAL requested_target_tag; side-effect-free, non-0 on failure)
int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
);

// 2. Open a compiled/cached static subgraph session (binds 16B model fp + subgraph ID + explicit config)
int32_t voice_accel_open_v3(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,    // e.g. "voxcpm2.locdit.b1" | "voxcpm2.base_lm.p0"
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
);

// 3. Synchronously execute one single-step static subgraph (device compute must finish before return)
int32_t voice_accel_run_v3(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,   uint32_t n_in,
    const VoiceTensorOut*      outputs,  uint32_t n_out
);

// 4. Release session and device memory (NULL allowed)
void voice_accel_close_v3(void* handle);

// 5. Retrieve last error detail (pure ASCII diagnostics)
const char* voice_accel_last_error_v3(void* handle);

// 6. Optional: build cache on-device from canonical calibration/export artifacts (required only when VOICE_ACCEL_FLAG_PREPARE is set)
int32_t voice_accel_prepare_cache_v3(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
);
```

> **Why only these 6 functions?**
> - Today a 150-line validation plugin backed by `ORT-QNN` runs cleanly;
> - Tomorrow swapping the plugin internals to **pure QNN C API** (cutting 24 MB ORT + ~400 MB ORT RAM down to just `15.6 MB` HTP runtime) requires **zero lines changed** in core Rust;
> - Later adding a MediaTek `NeuroPilot` or Apple `CoreML` plugin reuses the exact same 6 functions!

---

## 5. Asset & Cache System: `.qtts` Single Source of Truth + Zero Poisoning <a name="5-&#x8D44;&#x4EA7;&#x4E0E;&#x7F13;&#x5B58;&#x4F53;&#x7CFB;qtts-&#x5355;&#x4E00;&#x771F;&#x76F8;&#x6E90;--&#x96F6;&#x6295;&#x6BD2;"></a>

Each derived cache is managed by its owning module (`QRPK0003` in `crates/voice-hal/src/cpu/repack.rs` and `accel_bundle_manifest.json` verification in `plugins/common/cache_identity.h`); the QNN plugin itself is modularized across 4 executor modes under `plugins/voice-plugin-qnn/src/` (`exec_stateless.cpp`, `exec_kv.cpp`, `exec_recurrent.cpp`, `exec_kv_pair.cpp`):

```text
<cache_dir>/
  ├── <fp>_arm_i8mm_v3.repack                            # CPU KleidiAI 2D Q4 weight cache (QRPK0003, <fp>_<isa>_v3.repack, read-only mmap demand-paged)
  └── accel/qnn/gen_<stamp>/                             # Android precompiled accel assets (fail-closed isolated directory)
        ├── accel_bundle_manifest.json                   # model_fp + target_tag + runtime_abi=3 + SHA-256 of every file
        ├── voxcpm2.*.ctx.onnx                           # Offline precompiled QNN Context shell (ir_version <= 10)
        └── voxcpm2.*.ctx_qnn.bin                        # Weight-shared external context binary (when embed_mode=0)
```

> Note: Online `.onnx` compilation and cache rebuilds are disabled on Android, which loads only precompiled contexts verified by `accel_bundle_manifest.json`; non-Android CLIs build `<fp>_<sg>_v<arch>_<graph_id16>_v3.qnnctx` from source `.onnx` only when `VOICE_QNN_ALLOW_ONLINE_COMPILE=1` is explicitly set.

**Three hard rules**:
1. `.qtts` never embeds chipset-specific binaries (staying portable across devices);
2. Every derived cache binds tightly to `model_fingerprint (16B SHA-256 content digest)` + target arch + schema version, written via **unique temp filename + atomic `rename`** to eliminate weight-swap poisoning and multi-process races;
3. **APK size discipline**:
   - The base CPU-only core `libvoice_engine.so` stays around **`~1.7 MB`** (universal across devices, 0 vendor SDK deps);
   - The Qualcomm HTP plugin (`libvoice_plugin_qnn.so` + `libQnnHtp.so` + `libQnnSystem.so` + matching `VxxStub/Skel`) ships as a **standalone optional component** bucketed by arch, never bundling the 80 MB `libQnnHtpPrepare.so` into normal user APKs!

---

## 6. Fault Isolation, Screen-Off Power & Acceptance Gates <a name="6-&#x6545;&#x969C;&#x9694;&#x79BB;&#x606F;&#x5C4F;&#x529F;&#x8017;&#x4E0E;&#x9A8C;&#x6536;&#x95E8;&#x7981;"></a>

### 6.1 Deterministic Failure Matrix (No Silent Quality Loss, No Crashes) <a name="61-&#x786E;&#x5B9A;&#x6027;&#x5931;&#x8D25;&#x77E9;&#x9635;&#x7EDD;&#x4E0D;&#x9759;&#x9ED8;&#x964D;&#x8D28;&#x7EDD;&#x4E0D;&#x5D29;&#x6E83;"></a>

| Failure scenario | Handling policy | User experience |
| :--- | :--- | :--- |
| Non-Qualcomm device / missing plugin `.so` / SELinux denial / manifest mismatch | `resolve_voxcpm_accel_bundle` picks `CpuOnly` at startup and loads full CPU weights | Seamless; runs pure CPU path |
| Precompiled graph manifest or SHA-256 check fails / truncated / corrupt | On Android, `EngineBridge.kt` **fails closed to an isolated empty `cpu_fallback` directory so native code drops to `CpuOnly`** (if only optional LM shards fail natively, it stays in `HybridAccel`; no online rebuilds); **if `cpu_fallback` itself cannot be safely created/cleaned, init aborts (`false` + `lastInitError`) rather than running on a dirty directory**; non-Android CLIs rebuild from source graphs only when `VOICE_QNN_ALLOW_ONLINE_COMPILE=1` | Zero crash / never runs a dirty graph |
| `CancelToken` fires mid-inference | Checked at `LocDiT` patch or step boundaries; aborts and releases immediately | Millisecond response to skip/pause |
| NPU returns error / timeout / `NaN` output | **Current stream explicitly errors and terminates** (no dirty mid-stream fallback on stateful streams), poisons `AccelBackendHealth`, and next request automatically rebuilds on CPU | No pops/glitches, no hangs |
| Screen-off long listening & thermals (`ThermalLevel >= Moderate`) | VoxCPM2 HTP defaults to `PerfHint::Balanced` (overridable via `AccelOffloadConfig::initial_perf_hint`); when thermals reach `Moderate+`, `PerfHint::from_thermal` automatically drops to `PerfHint::Eco` | K60 measured `Balanced` 30/30 rounds **0 spikes**, `+0.0°C` |

### 6.2 Unified Acceptance Gate (Reuses `main`'s `bench-stage`) <a name="62-&#x7EDF;&#x4E00;&#x9A8C;&#x6536;&#x95E8;&#x7981;&#x590D;&#x7528;-main-&#x7684;-bench-stage"></a>
* Added `voice-cli bench-stage --stage locdit --qtts <vox2.qtts> [--plugin-dir <dir>]`: fixed inputs, fixed noise `seed`, outputs the exact same JSON schema as existing `bench-stage` (`p50_ms`, `p95_ms`, `first_call_ms`, `checksum`, `peak_rss_mb`);
* **Ship-blocking red lines** (real weights):
  1. End-to-end CPU vs CPU+HTP waveform **`SNR ≥ 22 dB`** (ideal `≥ 25 dB`);
  2. `tools/eval-bench` 32-utterance **SenseVoice zero-hallucination blind eval shows zero regression in `DEL` / `PINYIN_SER`**;
  3. 30 minutes of unplugged screen-off audiobook playback: **0 crashes, 0 memory growth, bounded battery temperature rise**.

---

## 7. Explicit v1 Non-Goals (Anti-Overengineering) <a name="7-v1-&#x575A;&#x51B3;&#x4E0D;&#x505A;&#x6E05;&#x5355;anti-overengineering-non-goals"></a>

To keep the architecture as clean, readable, and maintainable as `main`, **the following items are explicitly out of scope for v1**:
- ❌ **No** op-by-op automatic graph partitioning or general-purpose IR compiler;
- ❌ **No** dynamic work-stealing scheduler across CPU/GPU/NPU;
- ❌ **No** statically bundling the 80 MB `libQnnHtpPrepare.so` into the main APK at runtime;
- ❌ **No** async non-blocking device execution queues (v1 keeps Stages synchronous before return to eliminate dangling async pointers and lifetime complexity);
- ❌ **No** parallel multi-vendor plugin bring-up (v1 drives **Qualcomm QNN HTP** end-to-end on real silicon first; other vendors follow only after the interface is proven on hardware).

---

## 8. Historical Evolution Roadmap & Landing Status (from `a6ce84d` Plan) <a name="8-&#x5386;&#x53F2;&#x6F14;&#x8FDB;&#x8DEF;&#x7EBF;&#x4E0E;&#x843D;&#x5730;&#x72B6;&#x6001;&#x6E90;&#x81EA;-a6ce84d-&#x89C4;&#x5212;"></a>

| Phase | Core deliverable | Current status & notes |
| :--- | :--- | :--- |
| **Phase A · Minimal abstraction base** | Build `crates/voice-runtime/src/accel/` (`ExecutionProfile` / `CompiledSubgraph` / `AccelBackend`), model-side Stage traits, `hal/abi/plugin_abi.rs` (ABI v3) + `NpuCapability`, and land clean `VoxCPM2` | **✅ Landed on mainline** (abstractions consolidated under `crates/voice-runtime/src/accel/`) |
| **Phase B · Real-weight E2E & Full-NPU** | Calibrate & export real-weight `LocDiT` / `LocEnc` / `LM` shards; complete K60 (`v69` `HybridAccel`) and Xiaomi 15 (`v79` `FullAccel` + weight-shared `m=16` Prefill) E2E listening and SenseVoice blind evals | **✅ Landed on mainline** (`W8A16` selected to preserve `LocDiT` quality; offline arch-bucketed precompilation + `accel_bundle_manifest.json` verification) |
| **Phase C · ORT-free pure QNN C API (future optional)** | If further library size and RSS reductions are needed, swap plugin internals from ORT-QNN to pure QNN C API without changing ABI v3 | **⏳ Deferred for future evaluation** |

### Current Multi-Model & Multi-Backend Landing Index <a name="&#x5F53;&#x524D;&#x591A;&#x6A21;&#x578B;&#x4E0E;&#x591A;&#x540E;&#x7AEF;&#x843D;&#x5730;&#x7D22;&#x5F15;"></a>

- **Ming 3.0 TTS (20-subgraph offload)**: `crates/voice-ming/` supports 20-subgraph QNN HTP (`ming.dit`, `ming.feedback`, 6 AudioVAE segments, 6 prefill segments, 6 decode segments; `build/profiles/_ming_qnn.toml`) and experimental 20-subgraph LiteRT (`build/profiles/ming-litert-npu.toml`).
- **ACE Music Flash (dual vocoder backends)**: `crates/voice-ace/` runs arrangement/DiT on 18-subgraph varlen HTP (`build/profiles/_ace_qnn.toml`), while the vocoder supports both the **V79 NPU FP16 vocoder** (All-NPU low-power radio, `#235`/`#240`) and the standalone 16 KB-aligned **Vulkan 256f vocoder** (`tools/ace-flash/npu/vk_decoder/`, `#234`, loaded via `voice_hal::plugin_abi::NativeLibrary`).
- **LiteRT ABI v3 plugin (experimental)**: `plugins/voice-plugin-litert/` implements the same 6-function ABI v3 contract targeting MediaTek Dimensity / Google Tensor (`litert:npu`), sharing `plugins/common/cache_identity.h` with QNN.

---

## 9. Archived Historical Design Decisions (Finalized) <a name="9-&#x5386;&#x53F2;&#x8BBE;&#x8BA1;&#x51B3;&#x7B56;&#x5F52;&#x6863;&#x5DF2;&#x62CD;&#x677F;"></a>

The 3 key pre-Phase-A trade-offs below are now closed by real-device testing and locked into mainline:
1. **Quantization precision**: `LocDiT V2` locked to **`W8A16`** (`W8A8` produces audible high-frequency quantization hiss/sandiness); `LocEnc` and `LM` use per-channel `W4/W8A16`;
2. **Context binary generation**: Official distribution locked to **Option A (x86_64 offline precompilation per Hexagon arch bucket + SHA-256 manifest delivery; online compile disabled on Android)**; non-Android CLIs keep `VOICE_QNN_ALLOW_ONLINE_COMPILE=1` as a dev hook;
3. **Evolution mainline**: Phases A/B and Full-NPU have landed on `main` and upgraded to ABI v3.
