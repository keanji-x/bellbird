# Running Bellbird on the Apple Neural Engine with Core ML <a name="bellbird-apple-silicon--coreml-ane-&#x5DE5;&#x7A0B;-know-how-&#x4E0E;&#x907F;&#x5751;&#x5F55;"></a>

> **Scope**: Field-tested lessons from bringing Bellbird ACE Music Flash (5.12B + 293M DSpark) up on **Apple M3 Pro (`h15g`) / M4 Pro (`h16s`) / Xcode 26.1.1 / macOS 27 / iOS 18 SDK**—covering testing assumptions with small, targeted probes, per-rail hardware power profiling, root-cause fixes for metallic artifacts, cross-generation cache forensics, and 5 validated PRs (`#352` / `#353` / `#354` / `#359` / `#362`).
> **Structure**: Follows [ENGINEERING_KNOWHOW.md](ENGINEERING_KNOWHOW.md), separating **counter-intuitive Apple Silicon systems findings (Part I)**, **silent Apple ANE compiler bugs and numerical guardrails (Part II)**, and **Rust / Xcode / iOS toolchain and runtime pitfalls (Part III)**—written to carry over to future VoxCPM2 / Ming 3.0 ports and other generative models on Apple Silicon.

---

## Headline Results (Measured Before vs. After) <a name="&#x6838;&#x5FC3;&#x6210;&#x679C;&#x603B;&#x89C8;&#x4F18;&#x5316;&#x524D;&#x540E;&#x771F;&#x5B9E;&#x5BF9;&#x6BD4;"></a>

| Metric (28.16 s English vocals · 48 kHz stereo) | Initial baseline (INT8 + GPU `v128` ‖ ANE · 29 shards) | Final setup (16-slot core ANE + pure Rust CPU · `v256` sequential) | Net change |
| :--- | :---: | :---: | :---: |
| **M3 Pro end-to-end / RTF** | `38.9–45.4 s` (`1.38–1.61`) | **Fast `26.8 s` (`RTF 0.95`)** *(10s 16-slot measured `12.22 s`)* | **Faster than real time** |
| **M4 Pro end-to-end / RTF** | `163–338 s` *(cross-gen E5RT cache thrashing)* | **Fast `19.2 s` (`RTF 0.70`) / Bal `22.3 s` (`RTF 0.87`)** | **`8.5×–15.2×` faster** |
| **Peak SoC power (`PHPC`)** | `41.7–43.8 W` (GPU `27.8 W`) | **M3 Pro `19.9 W` / M4 Pro `14.0 W` (GPU `0.00 W`)** | **`-52% ~ -68%`** |
| **Full-track SoC energy** | `610–709 J` | **M3 Pro `368 J` / M4 Pro `237 J`** | **`-40% ~ -61%` energy** |
| **Peak `phys_footprint` (iOS Jetsam)** | `2.03–2.11 GiB` (M4 cache miss `2.66 GiB`) | **`0.50–0.94 GiB`** (`cpu_stages` hybrid incl. Q4 Text still `< 1 GiB`) | **`-55%–76%`** |
| **Active ANE slots / E5RT bundles** | `28` slots (`56` entries; M4 hits the 52 limit) | **`16` slots (`32` `.bundle` entries; 0 evictions)** | **Within M3/M4 headroom** |
| **Listening quality & audio fidelity** | Severe metallic artifacts (DiT `< 9 dB` / Prompt `-1.8 dB`) | **Studio-clean · zero metallic artifacts** (Prompt `+22.2 dB` / DiT `+26.5 dB`) | **Resolved** |

---

## Part I · 4 Apple Silicon Findings That Upend Android / CUDA Assumptions <a name="part-i--&#x6253;&#x7834;-android--cuda-&#x60EF;&#x6027;&#x7684;-4-&#x6761;-apple-silicon-&#x7CFB;&#x7EDF;&#x89C4;&#x5F8B;"></a>

### 1. On Unified Memory (UMA), Sequential ANE-Only Execution Outperformed Concurrent ANE ‖ GPU <a name="1-&#x7EDF;&#x4E00;&#x5185;&#x5B58;uma&#x4E0B;&#x5168;-ane-&#x987A;&#x5E8F;&#x6267;&#x884C;&#x5168;&#x9762;&#x51FB;&#x8D25;ane--gpu-&#x5F02;&#x6784;&#x5E76;&#x53D1;"></a>

- **Starting assumption** (carried over from Android SM8750 Hexagon HTP ‖ Adreno 830): Run the vocoder on GPU concurrently with the ANE to hide vocoder latency and shorten wall-clock time.
- **What we measured on M3 Pro** (AppleSMC 10 Hz per-rail hardware telemetry):
  1. **The GPU vocoder dominates power and memory**: Running `vocoder_128` on Core ML GPU pushes instantaneous SoC power to `30–36 W` (full-track peak `41.7–43.8 W`); just 7 vocoder chunks burn `261–273 J` (**46%–52%** of full-track energy) and add `+945 MiB` of memory;
  2. **UMA bandwidth contention stalls the ANE**: A 27 W GPU saturating LPDDR5 concurrently slows the co-running `lm4_lut4_g32` from `5.05 ms` to `11.49 ms` (**`2.28×` slowdown**);
  3. **Sequential ANE-only won on all four metrics**: Pinning the vocoder to `CPU_AND_NE` and running `vocoder_256` sequentially ([vocoder.rs](../crates/voice-apple-coreml/src/vocoder.rs))—and **never overlapping it with the LM on ANE** (otherwise the ANE scheduler favors large `vocoder` blocks and starves small `lm` dispatches to `51 ms`)—removed contention, recovered `~3–4 s` of LM time, and cut wall-clock by `14%–25%`, SoC energy by `38%–61%`, peak power by `41%–68%`, and memory by `~910 MiB`;
  4. **Eliminates the iOS background Metal restriction**: iOS forbids submitting Metal GPU work while backgrounded or locked (immediately failing with `kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted`). With 0 GPU calls across the entire pipeline, background and lock-screen playback avoids that OS restriction completely.

### 2. Apple's E5RT Cache Limit Is a Cross-Generation Constraint: 16 Core ANE Slots + Small Graphs and Text on Rust CPU <a name="2-&#x82F9;&#x679C;-e5rt-&#x7F13;&#x5B58;&#x69FD;&#x4F4D;&#x662F;&#x8DE8;&#x4EE3;&#x9690;&#x5F62;&#x7EA2;&#x7EBF;16-&#x69FD;&#x6838;&#x5FC3;-ane--&#x5C0F;&#x56FE;text-&#x7559;-rust-cpu&#x624D;&#x662F;&#x751C;&#x70B9;&#x533A;"></a>

- **Starting assumption**: Slice models as finely as possible for safety, or push 100% of subgraphs onto the ANE.
- **Observed behavior on M3 Pro and M4 Pro**:
  1. Every compiled Core ML ANE function occupies exactly **2** directory entries (`.bundle`) under `~/Library/Caches/com.apple.e5rt.e5bundlecache`;
  2. Both machines exhibited an undocumented, **strict per-app LRU cache ceiling**—roughly **60 entries (30 functions)** on M3 Pro, and even tighter on M4 Pro at roughly **52 entries (26 functions)**. Exceeding it triggers Belady-style cache thrashing, recompiling for `45–145 s` on every launch and driving peak memory to `2.6 GiB`;
  3. **Right-sized hourglass split**: Keep only the **16 steady-state bandwidth/compute-heavy core functions (32 bundles)** on ANE (`music0..5.verify_8`, `dspark_draft`, `dspark_append.n4`, `head_raw.n8`, `dit0..2_a/b`, `vocoder_256`; worst-case tail peak is `22` functions / `44` bundles). Move the 4 tiny linear graphs (`write`/`front_cond`/`front_step`/`tail`, only `169–249 ms` total on AMX/CPU) and the 24L dual text towers run once per track (`prompt`/`lyrics`, only `1.60 s` / `11 W` / 0 ANE slots on pure Rust `KleidiCpuBackend Q4_0G32`) into [cpu_stages/](../crates/voice-apple-coreml/src/cpu_stages/mod.rs). Steady-state stays anchored at **32 bundles** (safely inside the observed M3 Pro / M4 Pro ceilings), cuts app bundle size by `~0.8 GiB`, and sidesteps cross-generation ANE FP16 compiler bugs in the text towers.

### 3. Match Quantization and Sharding to the Bottleneck (Skip Blanket 4-Bit and Blind QNN Ports) <a name="3-&#x6309;&#x7269;&#x7406;&#x74F6;&#x9888;&#x5206;&#x6A21;&#x5757;&#x9009;&#x91CF;&#x5316;&#x4E0E;&#x5206;&#x7247;&#x4E25;&#x7981;&#x4E00;&#x5200;&#x5207;-4-bit-&#x6216;&#x7167;&#x642C;-qnn-&#x4E60;&#x60EF;"></a>

- **Hardware quantization limit on M3 Pro**: The M3 Pro (`h15g`) ANE **does not support `int4_block32`** (measured `37.6 s` load, `391 ms` latency, `+938 MiB` memory spike). Use native Apple ANE hardware paths instead: **`INT8_ch` (per-channel symmetric INT8)** or **`LUT6_g32` (6-bit `per_grouped_channel` palettization, `group=32`)**.
- **Why `LUT4` lost end-to-end**:
  - Dropping the `LM` to `LUT4_g32` speeds up a single step by `12.5%`, but logit drift slashes DSpark speculative acceptance `avg_commit` by `-15%` (nearly wiping out the speedup) and triggers premature EOS and low-frequency collapse in Balanced mode;
  - Both `dspark_draft` (`cos 0.888`) and `dit` (`cos 0.826`) break down at 4-bit, and `dspark` actually uses *more* energy at `LUT4` than `LUT6` (`80.0 vs 72.0 mJ`).
- **Mixed-precision assignment** (encoded in [quant_rules.py](../tools/ace-flash/coreml/quant_rules.py)):
  - **Bandwidth-bound workhorses (`music0..5` `6×4L`, `dspark_draft` 5L)** → **`LUT6_g32`** (`group=32` uses `22%` less energy than `group=16`, `cos 0.991–0.997`, preserves DSpark `avg_commit = 2.73`);
  - **Compute-bound + multi-step ODE error amplification (`dit0..2_a/b` `6×4L`)** → **`INT8_ch`** (`+9.10 dB` over `LUT6`, only `2 ms` slower per shard);
  - **KV projection & vocoder (`dspark_append`, `vocoder_256`)** → **`FP16`**; **vocab head (`head_raw`/`head`)** → **`W8`**.
- **QNN optimizations that hurt performance on Apple ANE**:
  - Merging the LM to `3×8L` is `+5.5%~+9.9%` *slower* and uses `13.7%` *more* energy on ANE than `6×4L`;
  - `6×1024 shift_conv`, used on QNN to avoid an 8 MB VTCM spill wall, runs `2.1×` *slower* (`119 vs 56 ms`) and uses `7×` more memory on Apple ANE, where the same 8 MB VTCM limit did not apply.

### 4. Single-Generation Testing Misses Cross-Generation Regressions: Safe Envelopes, Physical/Logical Splits, and a Two-Round Gate <a name="4-&#x5355;&#x4EE3;&#x6D4B;&#x8BD5;&#x5FC5;&#x6F0F;&#x8DE8;&#x4EE3;&#x5751;&#x5B89;&#x5168;&#x5305;&#x7EDC;--&#x7269;&#x7406;&#x903B;&#x8F91;&#x5206;&#x7247;&#x89E3;&#x8026;--&#x4E24;&#x8F6E;&#x52A0;&#x8F7D;&#x95E8;&#x7981;"></a>

- The **12L text tower** and **8L+Refiner `dit2`** worked cleanly on M3 Pro, yet moving them unchanged to M4 Pro (`h16s`) immediately triggered E5RT cache invalidation (`115 s` cold compile, `28–35 s` recompile on *every* warm launch, `+1.86 GiB` peak memory).
- **Three-part cross-generation safeguard**:
  1. **Hard per-graph safe envelope** ([quant_rules.py](../tools/ace-flash/coreml/quant_rules.py)): Every `.mlmodelc` is capped at **`≤ 4–6 layers` (`≤ 4 layers` with Cross-Attention), `≤ 5,500` MIL ops (`MAX_MIL_OPS_PER_SHARD = 5500`), and `≤ 250 MiB` weights**;
  2. **Physical/logical shard decoupling** ([bundle.rs](../crates/voice-apple-coreml/src/bundle.rs)): The runtime transparently chains `<id>_a/_b.mlmodelc`, so adjusting physical splits for future Apple chips requires shipping only a data-only `.bbpack` with 0 app code changes;
  3. **Two-round cross-generation load gate** ([compat_gate.py](../tools/ace-flash/coreml/compat_gate.py)): Run every subgraph for two consecutive rounds on ≥2 generations of real hardware, asserting `ANE ≥ 95%`, **2nd warm load `< 500 ms` and `< 120 MiB`**, `cos ≥ 0.995`, `e5bundlecache` growth `≤ 32`, and `round1 ⊆ round2` (0 LRU evictions).

---

## Part II · Silent ANE Compiler Failures and Numerical Safeguards <a name="part-ii--apple-ane-&#x7F16;&#x8BD1;&#x5668;&#x9759;&#x9ED8;-bug-&#x4E0E;&#x6570;&#x503C;-8-&#x6761;&#x94C1;&#x5F8B;"></a>

> The sharpest failure mode of Core ML on ANE is **silent fallback and silent miscompilation (no errors, no crashes—just 10× slower execution or severe metallic audio)**. Export must run an automated MIL linter on the *post-quantization* `_mil_program` ([ane_layers.py](../tools/ace-flash/coreml/ane_layers.py)), and runtime must assert residency programmatically via `MLComputePlan`. *(The source heading says eight rules, but the table lists ten (A1–A10).)*

| # | Observed symptom | Root cause (ANE compiler / hardware quirk) | Required workaround |
| :-: | :--- | :--- | :--- |
| **A1** | 4L DiT takes `655 ms`, `ANE = 0%` | 2D `nn.Linear` (`[N, C]`) triggers 100% silent CPU fallback | Rewrite every linear projection as **4D `[1, C, 1, N]` + `1×1 Conv2d`** (`10×` faster, `ANE 95.7%–100%`) |
| **A2** | 4L LM takes `49.5 ms`, `+914 MiB`, `ANE = 0%` | Mixing FP32 and FP16 I/O on subgraph boundaries | Standardize all ANE subgraph boundaries on **`fp16` 4D tensors** (drops to `8.19 ms` / `+41.4 MiB` / `ANE 99.7%`) |
| **A3** | Odd-layer reverse GDN silently produces `cos_ane = 0.009` | 4D `torch.flip` (MIL `reverse`) miscompiles on ANE | Ban `reverse`/`flip`; use static reversed **`torch.index_select`** |
| **A4** | `softplus` is constantly biased by `+ln(2) = 0.6931` | `in_proj_a(y) + dt_bias` followed by `abs()` triggers faulty ANE `conv+add+abs` fusion | Ban MIL `abs`; use **`torch.maximum(a, -a)`** |
| **A5** | MIL `clip` produces `+Inf`; padding noise pollutes L2-norm | One-sided `torch.clamp(min=...)` overflows FP32 `FLT_MAX` to FP16 `+Inf`; ANE conv leaves `~1e-3` residual noise in padding | Give every `clamp` explicit finite `min`/`max`; multiply GDN `q`/`k` by **`valid_mask`** |
| **A6** | `Prompt L3 SNR = -3.71 dB`, `24L cos = 0.234` (**metallic-artifact culprit #1**) | When `n == head_dim (256)`, a redundant 2D round-trip transpose fuses into ANE `o_proj` and scrambles 2048 channels | Go straight from attention output with **`.permute(0, 2, 1).reshape(1, C, 1, n)`** (`+42.88 dB` fix, up to `47.13 dB`) |
| **A7** | `DiT 24L SNR < 9 dB`, severe metallic artifacts (**culprit #2**) | ANE's built-in `F.silu` / `torch.sigmoid` LUT has a coarse accuracy floor (`max_abs = 0.015`), amplified exponentially through GDN + 6 ODE steps | Ban built-in `silu`/`sigmoid`; replace with all-negative-exponent, FP16-overflow-free **`sigmoid_fast(x) = exp(clamp(x, -14, 0)) / (1 + exp(clamp(-max(x, -x), -14, 0)))`** and **`silu_fast(x) = x * sigmoid_fast(x)`** (native `exp` precision `66.21 dB`, lifting DiT 24L to `26.47 dB`) |
| **A8** | Quantization `0/0` NaN warning; causal `conv1d` falls back to CPU; `.all` spikes to `5.9 GiB` | (1) `1e-6` underflows to 0 in FP16; (2) `F.pad + Conv2d(groups=6144)` drops to CPU; (3) `MLComputeUnitsAll` copies huge tensors across ANE/GPU splits (Vocoder SNR drops to `40.8 dB`) | (1) `fix_dead_zero_rows` uses **`eps = 1e-4`**; (2) rewrite long-sequence causal conv1d as 4-tap static shifts; (3) **hard-reject `MLComputeUnitsAll` in the bridge** ([coreml_bridge.mm](../crates/voice-apple-coreml/objc/coreml_bridge.mm)) |
| **A9** | `F.pixel_shuffle` hits **`0% ANE`** in FP16 and scrambles channels at INT8 `C=4096` | Core ML MIL `depth_to_space` triggers silent fallback and high-channel permutation bugs on the Apple ANE compiler (and upstream 5D `tile`/`repeat_interleave` drives monolithic `vocoder_256` activations to `6.6 GiB`) | **Ban `depth_to_space` and rank≥5 `tile`/`repeat_interleave`** (hard-enforced in [quant_rules.py](../tools/ace-flash/coreml/quant_rules.py) MIL linter and [compat_gate.py](../tools/ace-flash/coreml/compat_gate.py)); rewrite as **pure 4D two-step `reshape + permute`** ([export_vocoder_256_ab.py](../tools/ace-flash/coreml/export_vocoder_256_ab.py)) |
| **A10** | M1 (`H13G`) `music0` Layer 3 output drops to **`15.21 dB`** (vs M3 Pro `26.91 dB`, `-11.68 dB` gap) | M1 ANE compiler mis-fuses rank-3 equal-dimension **`transpose(0, 1)`** (e.g., `[8, 8, 256]`, `[16, 16, 128]`) into downstream 3D `att * sigmoid_fast(gate)` (no error, silent corruption) | Rewrite as **pure 4D slice + unequal-dim `transpose(1, 2)`** and 4D **`att_4d * sigmoid_fast(gate_4d)`** (M1 H13G recovers **`26.89 dB`**, 0 extra outputs; also clears equal-dim 3D `transpose(0, 1)` in `_LmShard4` GDN `prefill_16` `[16, 16, 128]` and `DsparkDraft` `[8, 8, 256]`), and add hard gates in [quant_rules.py](../tools/ace-flash/coreml/quant_rules.py) and [compat_gate.py](../tools/ace-flash/coreml/compat_gate.py) (resolving `const` perm per function scope and normalizing negative axes via `p % 3`) |

### 8 GB iPad Pro (M1) `vocoder_256` OOM → Pure FP16 Two-Shard Strip Decoding (`T=160, halo=16`) <a name="8-gb-ipad-pro-m1-vocoder_256-oom--&#x7EAF;-fp16-&#x4E24;&#x7247;&#x6761;&#x5E26;&#x89E3;&#x7801;t160-halo16&#x5B9E;&#x6D4B;&#x89C4;&#x5F8B;"></a>

- **Symptom**: Monolithic `vocoder_256.mlmodelc` runs cleanly on 16/24 GB Macs, yet hits a `6.6 GiB` transient peak and Jetsam OOM on an **8 GB M1 iPad Pro**. The culprit is not weight size—it is high-resolution 2D activations in `blocks_3..7` plus resident 5D `tile`/`repeat_interleave` tensors; **do not blindly quantize the vocoder to INT8/LUT6** (it doesn't shrink peak activations and degrades reconstruction fidelity).
- **Two-shard fix**: Stay **100% pure FP16**, splitting cleanly after `block.2` ([vocoder.rs](../crates/voice-apple-coreml/src/vocoder.rs) + [export_vocoder_256_ab.py](../tools/ace-flash/coreml/export_vocoder_256_ab.py)); steady-state active slots move from 16 (32 bundles) to **17 (34 bundles)**, peak **23 (46 bundles)**:
  - `vocoder_256_a.mlmodelc` (`bn + blocks_0..2`, `329.4 MiB`): `[256, 128] FP16 → [2, 512, 1024, 32] FP16`;
  - `vocoder_256_b.mlmodelc` (`blocks_3..7 + out_conv`, `32.85 MiB`): `[1, 512, T, 32] FP16 → [1, 2, T, 2048] FP16`, running overlapped strip decoding with exact receptive-field lower bound `halo >= 5*2+3 = 13` (default `T=160, halo=16`, 8 strips per channel) and seamless stitching; `strip_steps` is cross-checked between `accel_bundle_manifest.json` (`coreml_vocoder_256`) and `model.mil` with 0 hardcoded widths in Rust.
- **Measured on M1 iPad Pro and M3 Pro**:
  - **8 GB M1 iPad Pro**: `vocoder_256_a` cold compile peaks at **`599–849 MiB`** / ~**`300 ms`**; `vocoder_256_b` (`T=160`) cold compiles at **`1.46 s` / `1.74 GiB`** and runs warm at **`251–273 ms` / `1.75 GiB` (held at `<= 1.8 GiB`)**;
  - **M3 Pro / quality**: End-to-end vocoder runs **`+6.4%` faster** than monolithic, with STFT reconstruction SNR **`59.25 dB` (lossless-grade)**.

---

## Part III · Rust, Xcode, and iOS Toolchain & Runtime Checklist <a name="part-iii--rust--xcode--ios-&#x5DE5;&#x5177;&#x94FE;&#x4E0E;&#x8FD0;&#x884C;&#x6001;&#x907F;&#x5751;&#x6E05;&#x5355;"></a>

### 1. Four XCFramework & Rust Staticlib Gotchas ([build-ios-xcframework.sh](../scripts/build-ios-xcframework.sh)) <a name="1-xcframework--rust-&#x9759;&#x6001;&#x5E93;&#x6253;&#x5305;-4-&#x5927;&#x5751;build-ios-xcframeworksh"></a>
- **LLVM bitcode version mismatch**: `rustc` (LLVM 23) enables LTO by default and emits newer bitcode rejected by Xcode's Apple LLVM 17 (`Unknown attribute kind (102)`) → pass `--config 'profile.release.lto=false'`.
- **Exported symbols stripped away**: The workspace default `strip="symbols"` removes all Rust `extern "C"` exports → pass `--config 'profile.release.strip="none"'`, and verify critical symbols automatically via `nm -gU`.
- **Deployment target warnings**: Explicitly set `IPHONEOS_DEPLOYMENT_TARGET=18.0` / `MACOSX_DEPLOYMENT_TARGET=15.0`.
- **ObjC `+load` implicit registration dead-stripped**: If a Swift / Flutter host omits `-ObjC`, `+[BellbirdAppleBackendLoader load]` silently never runs → keep the 0-arg idempotent explicit entry point `bellbird_register_apple_backends()` ([bellbird_apple.h](../crates/voice-ios/include/bellbird_apple.h)) alongside `+load`.

### 2. Local Cargo, Apple Clang, and SIMD Differences on macOS <a name="2-mac-&#x5F00;&#x53D1;&#x673A;-cargo-&#x4E0E;-apple-clang--simd-&#x5DEE;&#x5F02;"></a>
- **Local `cranelift` clash**: If `~/.cargo/config.toml` sets `codegen-backend = "cranelift"`, override with `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm`.
- **SME2 assembly & R2 guard**: [voice-hal/build.rs](../crates/voice-hal/build.rs) skips SME2 assembly that relies on Linux's `___arm_tpidr2_save` when `target_vendor = "apple"`, retaining full `base + fp16 + dotprod + i8mm` KleidiAI acceleration; all ARM64 NEON `f32<->f16` and 4×4 transpose kernels are centralized in [quant.rs](../crates/voice-hal/src/cpu/quant.rs) (enforcing R2: 0 `core::arch`/`std::arch` outside `voice-hal`; the 4×4 transpose speeds up `head_raw` unpack by `19.3×`).

### 3. Multi-Core Parallelism Bug (Masked on 48-Core Linux, Crashes on 5-P-Core M3 Pro) <a name="3-&#x591A;&#x6838;&#x5E76;&#x884C;&#x9677;&#x9631;48-&#x6838;-linux-&#x9690;&#x85CF;5-p-&#x6838;-m3-pro-&#x79D2;&#x70B8;"></a>
- `ClusterThreadPool::parallel_chunks_mut(&mut slice, chunk_len, |chunk_start, sub| ...)` passes a **multi-chunk slice `sub`** (`(chunk_end - chunk_start) * chunk_len`), not a single chunk. On 48-core Linux CI each worker often receives 1 chunk, masking the bug—on a 5-P-core M3 Pro it panics out of bounds immediately. Always iterate `sub.chunks_exact_mut(stride)` inside the callback and back it with a 2-core thread-pool regression test ([text_tower.rs](../crates/voice-apple-coreml/src/cpu_stages/text_tower.rs)).

### 4. iOS Memory (Jetsam), Concurrency, and OS Integration Practices <a name="4-ios-&#x8FD0;&#x884C;&#x6001;&#x5185;&#x5B58;jetsam&#x5E76;&#x53D1;&#x4E0E;&#x7CFB;&#x7EDF;&#x63A5;&#x5165;&#x7EAA;&#x5F8B;"></a>
- **Lazy slot allocation (R8)**: [backend.rs](../crates/voice-apple-coreml/src/backend.rs) changes the 4 stateful slots to `[Option<Box<...>>; 4]` allocated on demand, immediately saving `146–278 MiB` of idle physical memory; Text Tower Q4 heap frees with the subgraph lifecycle and calls `advise_dontneed_prefix` on `Drop` to reclaim clean pages.
- **Transactional state commits + short locks**: Verify FP16 finiteness across all valid rows before committing persistent KV / GDN state (DSpark must skip invalid padding tail rows to avoid false poisoning); never hold the state lock during `CoreMlModel::open` disk/compile I/O; use lifetime-borrowed `CoreMlInput<'a>`/`CoreMlOutput<'a>` + `compile_fail` doctests in FFI to eliminate dangling pointers ([ffi.rs](../crates/voice-apple-coreml/src/ffi.rs)).
- **Lazy compilation + small-batch reuse of hot functions**: `LazyCoreMlFn` keeps uncalled branches out of the E5RT cache; point/small batches (`n=1` / `rem=1..3`) zero-pad into the hot `n=8` / `n=4` functions, saving 22 cache slots.
- **First-run cold compile & cache ops**: On first `.bbpack` download or after an iOS update, warm up shards serially (`open → drop`) to prevent concurrent `anecompilerd` OOMs; clear old `e5bundlecache` entries when swapping packs to avoid LRU thrashing; iOS hosts must enable the standard entitlement `com.apple.developer.kernel.increased-memory-limit`; parent `.qtts` packing passes `--omit-vk-blob` ([pack_ace_qtts.py](../tools/ace-flash/npu/pack_ace_qtts.py)) to save `345 MiB` directly.
- **Native topology & hardware admission**: [topology.rs](../crates/voice-hal/src/runtime/topology.rs) uses `sysctlbyname` (`hw.perflevel0/1`) to identify P/E cores, [thread_pool.rs](../crates/voice-hal/src/runtime/thread_pool.rs) maps `pthread_set_qos_class_self_np`, and thermal throttling hooks into `NSProcessInfo.thermalState`; the iOS Simulator is directly `Denied`, while real devices enter via `AllowSelfProbe("apple")` where [factory.rs](../crates/voice-apple-coreml/src/factory.rs) queries `[MLModel availableComputeDevices]` before promoting to `NpuCapability::apple_ane()`.

### 5. Sudo-Free Hardware Power Profiling (AppleSMC 10 Hz Per-Rail) <a name="5-&#x96F6;-sudo-&#x786C;&#x4EF6;&#x529F;&#x8017;&#x9A8C;&#x8BC1;&#x6CD5;applesmc-10-hz-&#x5206;&#x8F68;"></a>
- When tuning on M3 Pro / M4 Pro, don't rely only on single-module wall-clock times or guess at thermal steady state—sample real AppleSMC power rails at 10 Hz from user space via IOKit (`PHPC` total SoC / `PG0C` GPU / `PP0C` CPU / `PPSC` ANE+Fabric / `PZD1` DRAM / `PSTR` wall/system). **Always run a four-state calibration first (Idle / ANE-only / GPU-only / CPU-only) to confirm physical rail attribution**, then pick Pareto-optimal designs across integrated joules, peak watts, memory, and audio quality.
