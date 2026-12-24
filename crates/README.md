# Bellbird Rust Workspace (`crates/`)

All 14 crates follow a strict 5-layer **Hourglass** architecture (`L0`–`L4`): thin frozen contracts and hardware kernels at the bottom (`L0`–`L1`), a model-agnostic runtime waist (`L2`), shared TTS core + concrete modality crates (`L3`), and unified host/CLI entry points (`L4`).

```text
L4  Service & CLI     voice-service (libvoice_engine.so / C-ABI)   voice-cli
                              ▲                                        ▲
L3  Models & Core     voice-models (shared TTS core/frontend)          │
                      voice-voxcpm · voice-ming · voice-ace
                              ▲
L2  Runtime Waist     voice-runtime (EngineRuntime · NpuScheduler · .qtts · accel)
                              ▲
L1  Foundations       voice-nn · voice-dsp · voice-tokenizer · voice-align
                              ▲
L0  Contract & HAL    voice-contract (FROZEN) · voice-hal (exclusive SIMD/KleidiAI/ABI v3) · voice-probe (leaf)
```

## Layer-by-Layer Directory Map

| Layer | Crate | Role | Key Invariant |
| :--- | :--- | :--- | :--- |
| **L0** | [`voice-contract`](voice-contract/) | Frozen 6-API C-ABI (`voice_*` + `bellbird_stream_enable_audiobook`), error/stream types | **FROZEN** — never modify |
| **L0** | [`voice-hal`](voice-hal/) | Hardware abstraction: `cpu/` (KleidiAI, NEON, FP16 kernels, quant, repack), `runtime/` (topology, cluster pool, `overlapped_pool`, ADPF, arena), `abi/` (`dynlib`, ABI v3 plugin loader `plugin_abi`), `device/` (SoC registry) | Sole owner of CPU arch-specific SIMD intrinsics, `NativeLibrary` `dlopen`, & ABI v3 plugin loading |
| **L0** | [`voice-probe`](voice-probe/) | Zero-permission hardware & sandbox profiler (standalone leaf crate shared by `voice-cli` & `Bellbird-Detect.apk`) | Never linked into `libvoice_engine.so`; zero SIMD intrinsics |
| **L1** | [`voice-nn`](voice-nn/) | Pure-Rust neural layers (RMSNorm, RoPE, attention, compute backend traits) | Zero third-party deps, zero platform SIMD intrinsics |
| **L1** | [`voice-dsp`](voice-dsp/) | Audio DSP (`sonic` time-stretch, resampler, iSTFT, silence trimmer) | Independent from neural graph crates |
| **L1** | [`voice-tokenizer`](voice-tokenizer/) | Shared GPT-2 & SentencePiece BPE tokenizers | Reused across TTS & Music models |
| **L1** | [`voice-align`](voice-align/) | Streaming word/character alignment contract & DSP aligner | Shared by service & FFI |
| **L2** | [`voice-runtime`](voice-runtime/) | Model-agnostic `EngineRuntime`, `NpuScheduler`, `.qtts` container, `AccelBackend`, observation | Zero concrete model-crate dependencies |
| **L3** | [`voice-models`](voice-models/) | **Shared TTS core** (NOT a concrete model): `VoicePipeline`, `TtsFactory`, text frontend, voice store, style presets, mock backend | Concrete models depend on this; never vice versa |
| **L3** | [`voice-voxcpm`](voice-voxcpm/) | VoxCPM1.5 / VoxCPM2 TTS model (`engine/`, `pipeline/`, `accel/`) | Feature-gated (`voxcpm`) |
| **L3** | [`voice-ming`](voice-ming/) | Ming-Omni 0.5B TTS model | Feature-gated (`ming`) |
| **L3** | [`voice-ace`](voice-ace/) | ACE Music Flash model (`flash/`, `dspark/`, `pipeline/`, `frontend/`) | Feature-gated (`ace`); zero raw SIMD/direct `libc`/`rustfft` (uses `voice-dsp` stereo iSTFT, `voice_hal::f16_kernels`, & `voice_hal::plugin_abi::NativeLibrary`) |
| **L4** | [`voice-service`](voice-service/) | Unified App/CLI singleton (`music/`, `ffi/`), exports `bellbird_bridge.h` | Single kernel shared by Android JNI & `voice-cli` |
| **L4** | [`voice-cli`](voice-cli/) | Developer CLI (`verify-plugin`, `synth`, `music`, `stream-sim`) | Depends on `voice-service`, `voice-voxcpm`, `voice-models`, `voice-runtime`, `voice-hal`, `voice-probe`, `voice-dsp`, `voice-contract`; zero direct deps on `voice-ming` / `voice-ace` |

## Conventions

- **No SIMD outside `voice-hal`:** all arch-specific SIMD intrinsics and inline assembly live in `crates/voice-hal/src/cpu/`.
- **Backward-compatible facades:** domain folders inside `voice-hal` and `voice-ace` re-export stable paths at their crate root (`lib.rs`).
- **Orthogonal features in `voice-service`:** `default = ["mock-backend"]`, `voxcpm`, `ming`, `ace`, and `kleidiai-backend = ["voxcpm", "ming", "ace"]`.
