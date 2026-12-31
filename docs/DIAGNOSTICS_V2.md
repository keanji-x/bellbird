# Bellbird diagnostics v2

Open **Settings → Diagnostics**, reproduce once, then run **Run 5s Self-Check** when playback is idle. Review before copying. The [example](../app/android/app/src/test/resources/diagnostics-v2.md) is a synthetic renderer fixture, not a measured device baseline. For ACE Music models, the benchmark screen triggers `PublicSelfCheck.runMusic(context)` to measure Music RTF, TTFA (`firstPcmMs`), elapsed time, and audio duration on a fixed 10 s stereo benchmark separately from the TTS 5s self-check (`PublicSelfCheck.run`), while `DiagnosticsChannelHandler` queries `isHtpActive` separately after completion.

## What the sample controls

Protocol 1 uses VoxCPM2, the built-in `voxcpm_default` anchor, one public sentence (&#x201C;&#x6E05;&#x6668;&#x7684;&#x9633;&#x5149;&#x7167;&#x8FDB;&#x7A97;&#x53F0;&#xFF0C;&#x5C0F;&#x9E1F;&#x5728;&#x6811;&#x4E0A;&#x8F7B;&#x8F7B;&#x6B4C;&#x5531;&#x3002;&#x201D; (*"Morning sunlight shines onto the windowsill; little birds sing softly in the trees."*)), seed 42, rate 1, manual neutral control, no resolver, no retry and immediate pull. It bypasses cached anchor embeddings and prefix reuse. Compare matching protocol, core, pack, target, SDKs and anchor kind. Temperature, thermal scheduling, backend precision and cold anchor creation can change results. Never treat small differences in floating-point statistics as a fault by themselves.

The label describes a short audio sample. End-of-speech determines its duration. Wall time can exceed five seconds. The report measures the entire synthesis. The optional WAV contains at most the first five seconds, mono signed PCM16 at the loaded model’s output rate without metadata. Only successful EOF on a dedicated, zero-input native check can create this in-memory clip. The picker uses Android CREATE_DOCUMENT. Leaving the page or starting a new check invalidates the previous export. No ordinary audio, file names, user strings or raw logs are accepted by the exporter. Copy and saving are separate user actions.

## Read the evidence in this order

1. **Previous process**. Pair `previous_exit` with `previous_stage`. For CRASH_NATIVE at OPEN_P0/P1/RES/DIT/ENC, inspect that graph's manifest, SDK and opening path. INIT_PLUGIN points to discovery or loading. For ANCHOR_INIT check the reference path. For RUN_PREFILL, RUN_LM, RUN_DIT or RUN_VAE start with the corresponding worker. A phase is the latest active scope across threads and does not identify a faulting instruction. LOW_MEMORY, ANR and USER need different investigations. IDLE or unknown cannot localize a crash.
2. **Availability**. Check pack, staging and engine initialization before interpreting performance. In INVENTORY, MISSING means no successful open recorded, FAILED means an open failed, CPU indicates the selected CPU implementation. `open_failed=true` preserves a prior failure across fallback. A missing optional graph differs from a failed required one on slim packs.
3. **First output**. Compare setup → anchor and prefill → first patch → first emit → first PCM. If native output is prompt but PREVIEW first PCM is late, inspect the five-second audiobook startup buffer and reader scheduling. A short utterance may only release at EOF. SYSTEM and SELF_CHECK use immediate pull. Do not sum overlapped worker times.
4. **Numeric fault**. Compare LocEnc → base p0 → p1 → residual → LocDiT → latent → AudioVAE. Check failure and nonfinite counts before peaks. LocDiT is inside a feedback loop, and a digest aggregates calls. A high peak alone cannot establish temporal causality. Compare a known-good run with matching inputs. If velocity is finite but latent diverges, check CFG/Euler. If latent is clean, inspect PCM and anchor evidence.
5. **Audio fault**. Repeated seam-only jumps implicate output block assembly. Intra-block jumps warrant inspecting VAE, resampling, scaling or the latent path. A high-frequency Q3 with quiet Q4 explains why a short v1 tail can miss noise. Reproduce with the public clip. A clean generated stream with preview underruns points toward delivery. External mixers and reader behavior are outside this measurement.

## Schema

The app receives the report and a separate, nullable verdict in one snapshot. The page presents the report as plain text and copies it verbatim. It never parses Markdown or extracts state from display text. Only a successful manual check can return a separate export ID. This ID is excluded from the report.

For external analysis, parse the fenced report by lines, accepting appended fields. Keys and section labels are constants. Values are locale-independent numbers, booleans or closed enums. `unknown` denotes unavailable evidence. A zero call count gives no amplitude or average. No raw strings cross the diagnostic JNI boundary.

| Fields | Meaning |
| --- | --- |
| core_code, sdk, process_bits, page_bytes | APK code, Android API level, process width and runtime page size |
| target, cdsp_visible | Registry target `V69/V73/V75/V79/V81/V85/LITERT_NPU/LITERT_GPU` (mapped from `qnn:v*`, `litert:npu`, `litert:gpu`) or `UNKNOWN`, and visibility of a CDSP node. Visibility alone does not establish offload |
| previous_exit, previous_exit_code, previous_subreason, previous_pss_mb, previous_rss_mb, previous_exit_hint | Android's latest package exit enum (UNKNOWN, CRASH, CRASH_NATIVE, LOW_MEMORY, ANR, USER, OTHER), raw `reason` integer (e.g. 17 for Android 17 QPR2 `REASON_MEMORY_LIMITER`), `subreason` when exposed via OS reflection, PSS/RSS in MiB (`>= 0`), and whitelist-classified `ExitHint` (NONE, FGS_NOT_IN_TIME, FGS_NOT_ALLOWED, FGS_TIMEOUT, MEMORY_LIMITER, OOM, SECURITY, ILLEGAL_STATE, CLASS_CAST, UNSATISFIED_LINK, TRANSACTION_TOO_LARGE, OTHER). Raw description text is never emitted |
| previous_jvm_crash, previous_jvm_thread, previous_jvm_site | Closed-enum last uncaught JVM crash breadcrumb (`noBackupFilesDir/jvm_crash.code`, 16 bytes v2 using explicit stable numeric codes + `core_code` + `boot_id`, first exception wins, delayed consumption cleared only after reaching `READY` while chaining to the prior default handler). Never stores messages, class names, thread names or paths |
| previous_stage, stage_count | Saved native phase (VoxCPM `OPEN_P0/P1/RES/DIT/ENC`, `ANCHOR_INIT`, `RUN_PREFILL/LM/DIT/VAE`, and Ming `OPEN_MING_DIT/WAVE/PREFILL/DECODE`; ACE Music sessions report via `model_family=MUSIC` and `PublicSelfCheck.runMusic`) and transition count in the 8-byte breadcrumb file (`noBackupFilesDir/synthesis.stage`) |
| soc, soc_vendor, soc_match, mem_total_mb, mem_avail_mb, mem_low, cache_free, apusys_visible, thermal, lmk_report | Zero-PII device profile derived strictly from `SOC_REGISTRY_SEEDS` (never `displaySocCode`), memory/bucketed cache space, auxiliary `/dev/apusys` visibility (never rejects NPU), thermal status and `isLowMemoryKillReportSupported()`. No `/vendor/lib64` scanning or vendor service calls on export |
| model_family, active_backend, active_accel, active_vendor, fully_delegated, recovery, native_trace | Active model family (`UNKNOWN/VOXCPM2/MING/MUSIC`), closed-enum accelerator identity, crash-loop recovery state (`NONE/CRASH_LOOP`), and bounded tombstone parser state (`AVAILABLE/NO_TRACE/TRUNCATED/INVALID/TIMEOUT/UNSUPPORTED`). When `model_family=MING` completes audio (`DONE`) without VoxCPM observation, self-check verdict reports `INCOMPLETE` rather than `SYNTHESIS_FAILED` |
| [EXIT_HISTORY] | Up to 8 recent exits (queried from up to 32 historical records) with `reason`, `code`, `status`, `sub` (`getSubReason` reflective optional enhancement), coarse `imp` (`FG/BG/OTHER`), `pss`/`rss` MiB, `age` bucket, 4-tier attribution `match` (`EXACT/SAME_VERSION/CORRELATED/UNATTRIBUTED`; `EXACT` requires matching role + `core_code` + previous launch's persisted `boot_id` from `noBackupFilesDir/last_boot_id.bin`), `trace` availability (`true/false/unknown`) and closed `hint`. PID/UID/timestamps are never emitted |
| [NATIVE_CRASH] | Bounded, sanitized raw `tombstone.proto` summary (API 31+, max 4 MiB, 500 ms total budget including stream open, max 12 frames, cached on single background thread with completion notification). Matches crashing thread by top-level `tid`, preserves proto3 zero-value defaults (`si_code=0`, `has_fault_address=true` with omitted addr -> `NULL`), classifies `abort_hint` and `NativeLib` (only explicitly named libraries emit `rel_pc`/`build_id`; `APP_OTHER/SYSTEM_OTHER/VENDOR_OTHER/UNKNOWN` redact both at parse and render layers). Never emits absolute PC/SP, registers, memory mappings, function names or paths |
| pack, signature_rejected, pack_code, pack_init | Discovery trust state, rejected signatures, version and last companion attempt, preserved across local fallback |
| source, qnn_plugin, litert_plugin, accel_stage, init, init_step, init_error | Winning or attempted source tier, QNN/LiteRT presence, staging verification, initialization result, last reached cold-start step (`NONE/VOICES_DIR/SCAN_PACKS/STAGE_ACCEL/OPEN_NATIVE/SEED_ANCHORS/FINALIZE/DONE`) and closed-enum caught initialization error (`CrashKind`) |
| htp_active, batch4 | Engine capabilities. Per-stream operator rows describe the selected implementation |
| anchor_before, anchor_reload, default_anchor | Default file before init, winning source reload result and current file availability |
| streams, [n], first, underruns | Up to three recent ordinary PREVIEW, SYSTEM or AIDL_SINGLE measurements, newest first. First denotes the first recorded attempt since startup. Underruns are preview AudioTrack counters. The separate batch-4 lane protocol is not reported as five B1 graphs |
| outcome | DONE, CANCELLED, OPEN_FAILED, READ_FAILED, REJECTED, PLAYBACK_FAILED or FAILED. A partial stream may lack final timing and EOS |
| [INVENTORY], [SELF_CHECK], protocol, verdict | Last engine catalog, optional latest manual run, comparison protocol and deterministic classification |
| base_lm.p0, base_lm.p1, res_lm, locdit.b1, locenc.b1 | Stable operator IDs 1–5. CPU p0 ends after layer 14 (exclusive upper bound), p1 includes final norm. DiT counts velocity evaluations, including the positive and negative lanes |
| backend, sdk, open_failed | HTP, CPU, MISSING, FAILED, PLUGIN or UNKNOWN. Graph SDK is the numeric major/minor of that graph's qnn_sdk_version in the staged bundle manifest. Never infer it from Android SDK, target or runtime libraries |
| calls, max_abs, rms, nan_inf_count, avg_ms_per_call | Calls including failed attempts (cooperative cancellation does not mark a backend failed), maximum absolute finite output, element-weighted finite RMS, nonfinite element count and mean call time in ms. Prefill and decode can have different shapes |
| setup_ms, anchor_ms, prefill_ms | Start to worker setup, reference acquisition including lazy encoding, and cumulative LM prefill |
| first_patch_ms, first_emit_ms, first_pcm_ms | Elapsed until first predicted patch, first native PCM enqueue attempt and first Android read. Self-check starts its synthesis clock after engine initialization. Ordinary routes measure from request start |
| lm_ms_p, dit_ms_p, vae_ms_p | Cumulative LM decode including projections and stop head, diffusion solver and decoder times divided by emitted patches. Excludes prefill. VAE batches may contain several patches |
| total_ms, audio_ms, rtf | Native start through final output flush including queue pressure, delivered PCM duration, and total/audio. RTF above 1 means slower than real time on that path |
| patches, eos_stopped, max_len_hit | Produced patch count, any sentence stopped by the head, any sentence exhausted its allowance. Both flags may be true across sentences |
| lm_nan_inf, dit_nan_inf, latent_nan_inf | Base plus residual nonfinite outputs, velocity nonfinite outputs and nonfinite latent or CFG/Euler state |
| latent_peak, latent_tail_peak | Maximum absolute finite latent over the request and its final patch |
| anchor_kind, anchor_patches | NONE, BUNDLED (including legacy built-in files), COLD_GEN, CLONED, DESIGNED or UNKNOWN and reference patch count. Unmarked legacy custom files have unknown origin |
| anchor_rms_dbfs, anchor_jumps, anchor_healthy, anchor_failed, anchor_audit_ms | Measured reference level, steps above 0.35 full scale, existing waveform gate, acquisition/encoding failure and optional post-synthesis audit duration. The check decodes only the public anchor after output. Normal streams reuse version-matched summaries when available. Missing measurements remain unknown |
| style_applied, speed_x100, wsola_active | Any applied control, actual rate ×100, activation of time scaling |
| peak_abs, clip_count, hard_jump_count | PCM16 magnitude up to 32768, samples on either rail and absolute deltas ≥16384 |
| boundary_jumps, intra_jumps | Delta at the first delivered sample of an engine output block vs all other deltas. Splitting a block across JNI reads creates no artificial seam. Adjacent patches decoded in one block count as intra. The sum equals hard_jump_count when both known |
| body_rms_dbfs, tail_rms_dbfs, tail_hf_ratio | v1 body and final 110–120 ms, or the entire short signal as tail |
| tail_q1…tail_q4, samples, rms_dbfs, hf_ratio, jumps | Oldest to newest 250 ms bins at 24 kHz. Q4 includes the last partial millisecond (0–23 extra samples). Short clips right-align. Missing windows have zero samples. Level is 10 log10(mean square / 32768²), floored at −120. HF proxy is sum of within-window squared differences / (4 × energy), unknown for silence or one sample. Steps belong to the arriving sample |

## Protocol 1 verdict priority

Apply the first matching row. The rules are triage hints. HEALTHY only covers the tested conditions.

| Evidence | Verdict |
| --- | --- |
| No observation, initialization unavailable | ENGINE_NOT_READY |
| No observation after rejection or other failure | SYNTHESIS_FAILED |
| Operator failure, nonfinite operator output or invalid latent state | SUBGRAPH_ANOMALY |
| Reference generation or encoding failed | ANCHOR_FAILED |
| Non-DONE synthesis | SYNTHESIS_FAILED |
| Missing PCM | INCOMPLETE |
| Failed anchor waveform gate (finite, RMS ≥0.025, clip ratio ≤0.001, high-jump ratio ≤0.015) | ANCHOR_CONTAMINATED |
| At least one output seam jump | STREAM_BOUNDARY_ARTIFACT |
| An intra-block hard jump, silence, a rail sample, or any quarter above −65 dBFS with HF ≥0.65 | PCM_ANOMALY |
| Length limit, missing EOS, no patches, missing total, or (VoxCPM2/UNKNOWN) missing anchor audit or required graph fingerprint / (Ming) missing per-stream LM backend or fallback flag | INCOMPLETE |
| (VoxCPM2/UNKNOWN) Non-HTP required graph, (Ming) non-accelerated LM backend or triggered fault fallback, RTF >1 or first PCM >2000 ms | SLOW_OR_FALLBACK |
| Otherwise | HEALTHY |

## Add an operator or implementation

1. Register a fresh stable ID and bind it via caller-supplied `op_bindings` (model-agnostic since PR #163; see [observation/mod.rs](../crates/voice-runtime/src/observation/mod.rs)). Do not reuse IDs. For a new backend, keep the logical ID, append a backend code on both sides and set it where the runtime commits the implementation. Keep input-dependent labels out of the registry.
2. At the execution boundary start a `Probe`, record failure with `inspect_err` and finish on the actual output before reuse. Reuse its finiteness result when there is an existing guard. The owning stream attaches its observation on the worker. Pass the same observation explicitly to any additional worker. Reserve separate scopes for nested synthesis.
3. The private v2 array starts with version, header length, row stride and row count, followed by stream scalars and rows of ID, backend, SDK major/minor, calls, peak, RMS, nonfinite count, mean ms and open-failed flag. Header slots `[34]` (`StreamLmBackend`: `0=UNKNOWN`, `1=ACCEL`, `2=CPU`, platform-agnostic across QNN HTP, LiteRT NPU, and CoreML ANE) and `[35]` (`stream_fallback_triggered`: `0/1`) are appended at the end of the header (`header=36`). Append new columns only. [Kotlin](../app/android/app/src/main/kotlin/io/bellbird/tts/diagnostics/Observation.kt) checks bounds, duplicate IDs and numeric domains. New IDs render as `op_N` until given a static label. No FFI, JNI, Flutter or AIDL edits are needed for additional rows within the 1024-double capacity. Change protocol when the baseline inputs or required operators change.
4. Test both successful and rejected calls, an unknown extension, stale data, and snapshot privacy. Run `cargo test --release -p voice-runtime operator_cost -- --ignored --nocapture` for comparative probe cost. Measure full utterances on target hardware separately.
