# AGENTS.md — Bellbird AI Agent Instructions

This repository is **Bellbird**, an offline Android neural TTS engine (`libvoice_engine.so`, Rust + Arm KleidiAI) with standalone ABI v3 NPU plugins (`plugins/`) and a zero-permission hardware profiler (`tools/detect-app/`, `Bellbird-Detect.apk`).

## Quick Task Routing

| User request | Action |
| :--- | :--- |
| "Build an APK / package NPU APK / push latest APK to phone" (&#x4E2D;&#x6587;&#xFF1A;&#x300C;&#x6253;&#x4E00;&#x4E2A; APK / &#x6253;&#x5305; NPU &#x7248; / &#x63A8;&#x6700;&#x65B0;&#x5B89;&#x88C5;&#x5305;&#x5230;&#x624B;&#x673A;&#x300D;) | Read [`docs/BUILD_APK.md`](docs/BUILD_APK.md) ([ZH](docs/BUILD_APK.zh-CN.md)). Run `python3 scripts/build-apk.py --list-profiles --json`, run `--profile <id> --doctor --json` until `"ready": true` (default profile is Full-NPU slim `voxcpm2-npu-v79`, using gitignored `build/local.toml` or CLI overrides), then execute `scripts/build-apk.py [--profile <id>] [--push]`. Never commit `build/local.toml` or leave staged assets in `app/android/app/src/main/assets/`. |
| "Adapt my phone / detect my device / enable ADB / submit a Device Hardware Report / add a SoC to `soc_registry.toml` / help me contribute my phone" (&#x4E2D;&#x6587;&#xFF1A;&#x300C;&#x5E2E;&#x6211;&#x9002;&#x914D;&#x624B;&#x673A; / &#x68C0;&#x6D4B;&#x786C;&#x4EF6; / &#x5F00; ADB / &#x63D0;&#x8BBE;&#x5907;&#x62A5;&#x544A; / &#x52A0;&#x4E00;&#x4E2A;&#x82AF;&#x7247;&#x300D;) | **Read and execute [`docs/AI_ONBOARDING.zh-CN.md`](docs/AI_ONBOARDING.zh-CN.md)** (Chinese) or **[`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md)** (English) step by step. |
| Add or edit a chipset in `crates/voice-hal/soc_registry.toml` | Follow the schema rules in `docs/AI_ONBOARDING.md` (Phase 3), then run `python3 scripts/gen_soc_arches_header.py --check` and `cargo test -p voice-probe`. |
| Verify an NPU plugin `.so` (ABI v3) | Run `cargo run -p voice-cli -- verify-plugin <plugin.so>` (static ELF64/16KB/symbol audit first). Only run `--execute` inside a credential-free, network-isolated environment or target device. |
| Run full Level 1 real-device NPU verification | Run `./scripts/contrib-npu-verify.sh --qtts <model.qtts> --plugin-dir <dir> --out-dir ./npu-verify-out`. Never bypass its non-CPU fallback gate. |

## Non-Negotiable Architecture & Safety Rules

1. **Frozen C-ABI Contract:** NEVER modify `crates/voice-contract/` (6-API, 11 `voice_*` symbols + `bellbird_stream_enable_audiobook`).
2. **Zero Vendor SDK Pollution in Core Engine:** `libvoice_engine.so` MUST only link Bionic system libraries (`DT_NEEDED`), stay 16 KB page-aligned (`PT_LOAD` `0x4000`), and lazily `dlopen` optional ABI v3 plugins (`crates/voice-hal/include/voice_accel_plugin.h`). Keep hardware probe reporting isolated in the standalone `voice-probe` leaf crate (never linked into `libvoice_engine.so`).
3. **Single Source of Truth for SoC Registry:** `crates/voice-hal/soc_registry.toml` drives Rust (`build.rs` -> `OUT_DIR` only), C (`crates/voice-hal/include/voice_soc_arches.h` via `scripts/gen_soc_arches_header.py`), and Python (`tools/qnn-locdit-export/compile_htp_offline.py`). Only record numeric `soc_ids` backed by real-device output or Linux `qcom,ids.h`; non-Qualcomm entries MUST set `soc_ids = []`, `qnn_soc_model = 0`, `hexagon_arch = 0`. New chips MUST start with `status = "detect_only"`.
4. **Strict Privacy & Consent:** Never collect or publish IMEI, Android ID, `ro.serialno`, MAC addresses, or local username paths. Always show the user the exact Issue body, PR body, or `git diff` and wait for explicit confirmation before running `gh issue create`, `git push`, or `gh pr create`.
5. **Respect Device & OS Controls:** Never attempt to bypass ADB authorization dialogs, OEM USB install restrictions (`INSTALL_FAILED_USER_RESTRICTED`), or Android sandbox boundaries; instruct the user to tap confirmation on their phone screen instead.

## Standard Verification Gates

```bash
git diff --exit-code -- crates/voice-contract/
python3 scripts/gen_soc_arches_header.py --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p voice-probe
pytest -q tools/qtts-packer/tests tools/qnn-locdit-export/test_compile_htp_offline.py scripts/tests/test_verify_npu_summary.py
```
