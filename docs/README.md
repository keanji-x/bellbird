# Bellbird Developer Documentation Index <a name="bellbird-&#x5F00;&#x53D1;&#x6587;&#x6863;&#x5BFC;&#x822A;"></a>

Bellbird currently focuses on offline on-device NPU inference optimization for **VoxCPM2 2.0B (48 kHz)**, **Ming 3.0 TTS 0.5B**, **ACE Music Flash**, and an optional **0.6B emotion director model**. The core native library `libvoice_engine.so` (`~1.8 MB`) strictly maintains zero vendor SDK pollution, lazily loading standalone accelerator plugins via ABI v3 and failing closed to Arm KleidiAI CPU on any fault.

## Documentation Index <a name="&#x6587;&#x6863;&#x7D22;&#x5F15;"></a>

| Topic | Document | Description |
| :--- | :--- | :--- |
| **Directory & Layering Guide** | [Rust Crates Guide](../crates/README.md) · [Offline Tools Guide](../tools/README.md) | 14-crate hourglass layer responsibilities, plus a directory map of export/packing/probe/eval tools |
| **Device Onboarding (AI-Guided / Beginner-Friendly)** | [AI Onboarding Playbook (ZH)](AI_ONBOARDING.zh-CN.md) · [AI Playbook (EN)](AI_ONBOARDING.md) | Hand directly to any AI to walk through device detection, ADB troubleshooting, hardware reporting, or a 12-line SoC PR |
| **NPU Contributions & Plugin Dev** | [Contributing NPU (ZH)](CONTRIBUTING_NPU.zh-CN.md) · [Contributing NPU (EN)](CONTRIBUTING_NPU.md) | Level 0 hardware reports, Level 1 real-device promotion (`scripts/contrib-npu-verify.sh`), Level 2 standalone ABI v3 plugins and `verify-plugin` |
| **Profile-Driven APK Packaging** | [APK Build Guide (ZH)](BUILD_APK.zh-CN.md) · [APK Build Guide (EN)](BUILD_APK.md) | `scripts/build-apk.py` + `build/profiles/`, defaulting to Full-NPU slim builds with `--bundle-prosody` for embedded director support |
| **Real-Device Perf & Power** | [Device Benchmarks](BENCHMARKS.md) · [Blind Drop-Word Eval Playbook](BENCHMARK_DESIGN.md) | Xiaomi 15 / Redmi K60 measurements and the 32-sentence SenseVoice zero-hallucination blind gate |
| **Heterogeneous NPU Architecture** | [Heterogeneous Architecture](HETEROGENEOUS_ARCHITECTURE.md) | Coarse-grained Stage traits, ABI v3 contract, `ExecutionProfile`, fault isolation, and power policy |
| **On-Device Engineering Know-How & Pitfalls** | [Engineering Know-How & SoC Pitfalls](ENGINEERING_KNOWHOW.md) · [Apple Silicon / ANE Pitfalls](APPLE_ANE_KNOWHOW.md) | Counter-intuitive mobile GPU/NPU+GPU tuning, UMA memory-wall checklist, Qualcomm QNN/ORT, and Apple Silicon CoreML ANE field notes |
| **Config Architecture & Build Profiles** | [Config Architecture](CONFIG_ARCHITECTURE.md) | `soc_registry.toml` single source of truth, layered `build/profiles/` configs, and runtime `ExecutionProfile` |
| **Model Container & Packing Spec** | [`.qtts` Format Spec](QTTS_FORMAT.md) · [Packer Guide](../tools/qtts-packer/README.md) | Device-agnostic quantized weight layout, 64 B-aligned zero-copy `mmap`, and local `.repack` cache |
| **Release & Signing Flow** | [Releasing Guide](RELEASING.md) | Core APK + signed `.bbpack` releases, `release_catalog.py` checks, and rollback policy |
| **Diagnostics & Playback** | [Diagnostics v2 Spec](DIAGNOSTICS_V2.md) · [Playback Consolidation](VOICE_CONSOLIDATION.md) | Redacted diagnostic reports, self-test protocol, 24/48 kHz output, and AIDL contract |
| **Product & UI/UX Architecture** | [Product & UX Design](PRODUCT_UX_ARCHITECTURE.md) | Function-led UI/UX, capability-driven slots, and phased rollout plan |
| **Android App & C-ABI Contract** | [Android App Guide](../app/README.md) · [Frozen C Header](../crates/voice-contract/include/voice_engine.h) | Pure native `BellbirdTtsService`, single-page Flutter UI, persona editor, and frozen 6-API contract |

## Fast Local Checks Without Model Weights <a name="&#x65E0;&#x6A21;&#x578B;&#x6743;&#x91CD;&#x5FEB;&#x901F;&#x672C;&#x5730;&#x68C0;&#x67E5;"></a>

Run the following commands from the repository root to verify the Rust core, SoC registry sync, and minimal ABI v3 template plugin (no large model weight downloads required):

```bash
git diff --exit-code -- crates/voice-contract/
python3 scripts/gen_soc_arches_header.py --check
python3 scripts/release_catalog.py --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p voice-probe
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/qtts-packer/tests \
  tools/qnn-locdit-export/test_compile_htp_offline.py \
  tools/qnn-locdit-export/test_model_recipe.py \
  tools/qnn-locdit-export/test_lm_prefill.py \
  tools/qnn-locdit-export/test_export_common.py \
  scripts/tests \
  tools/ming-export/test_ming_export.py \
  tools/litert-export/test_export_ming_litert.py \
  tools/ace-flash/npu/tests/test_pack_ace_qtts.py \
  tools/ace-flash/npu/tests/test_vk_decoder.py
```

Cross-compile the real Android `arm64-v8a` inference library (requires the Rust `aarch64-linux-android` target and Android NDK r29):

```bash
VOICE_BACKEND=kleidiai-backend bash scripts/build-android.sh
```
