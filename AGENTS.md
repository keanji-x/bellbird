# AGENTS.md — Bellbird AI Agent Instructions

This repository is **Bellbird**, an offline Android neural TTS engine (`libvoice_engine.so`, Rust + Arm KleidiAI) with standalone ABI v3 NPU plugins (`plugins/`) and a zero-permission hardware profiler (`tools/detect-app/`, `Bellbird-Detect.apk`).

## Quick Task Routing

| User request | Action |
| :--- | :--- |
| "Build an APK / package NPU APK / push latest APK to phone" (中文：「打一个 APK / 打包 NPU 版 / 推最新安装包到手机」) | Read [`docs/BUILD_APK.md`](docs/BUILD_APK.md) ([中文](docs/BUILD_APK.zh-CN.md)). Run `python3 scripts/build-apk.py --list-profiles --json`, run `--profile <id> --doctor --json` until `"ready": true` (default profile is Full-NPU slim `voxcpm2-npu-v79`, using gitignored `build/local.toml` or CLI overrides), then execute `scripts/build-apk.py [--profile <id>] [--bundle-prosody] [--push] [--with-prosody]`. Never commit `build/local.toml` or leave staged assets in `app/android/app/src/main/assets/`. |
| "Adapt my phone / detect my device / enable ADB / submit a Device Hardware Report / add a SoC to `soc_registry.toml` / help me contribute my phone" (中文：「帮我适配手机 / 检测硬件 / 开 ADB / 提设备报告 / 加一个芯片」) | **Read and execute [`docs/AI_ONBOARDING.zh-CN.md`](docs/AI_ONBOARDING.zh-CN.md)** (Chinese) or **[`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md)** (English) step by step. |
| Add or edit a chipset in `crates/voice-hal/soc_registry.toml` | Follow the schema rules in `docs/AI_ONBOARDING.md` (Phase 3), then run `python3 scripts/gen_soc_arches_header.py --check` and `cargo test -p voice-hal --features device-probe`. |
| Verify an NPU plugin `.so` (ABI v3) | Run `cargo run -p voice-cli -- verify-plugin <plugin.so>` (static ELF64/16KB/symbol audit first). Only run `--execute` inside a credential-free, network-isolated environment or target device. |
| Run full Level 1 real-device NPU verification | Run `./scripts/contrib-npu-verify.sh --qtts <model.qtts> --plugin-dir <dir> --out-dir ./npu-verify-out`. Never bypass its non-CPU fallback gate. |

## Non-Negotiable Architecture & Safety Rules

1. **Frozen C-ABI Contract:** NEVER modify `crates/voice-contract/` (6-API, 11 `voice_*` symbols + `bellbird_stream_enable_audiobook`).
2. **Zero Vendor SDK Pollution in Core Engine:** `libvoice_engine.so` MUST only link Bionic system libraries (`DT_NEEDED`), stay 16 KB page-aligned (`PT_LOAD` `0x4000`), and lazily `dlopen` optional ABI v3 plugins (`crates/voice-hal/include/voice_accel_plugin.h`). Keep `probe_report` gated behind `--features device-probe`.
3. **Single Source of Truth for SoC Registry:** `crates/voice-hal/soc_registry.toml` drives Rust (`build.rs` -> `OUT_DIR` only), C (`crates/voice-hal/include/voice_soc_arches.h` via `scripts/gen_soc_arches_header.py`), and Python (`tools/qnn-locdit-export/compile_htp_offline.py`). Only record numeric `soc_ids` backed by real-device output or Linux `qcom,ids.h`; non-Qualcomm entries MUST set `soc_ids = []`, `qnn_soc_model = 0`, `hexagon_arch = 0`. New chips MUST start with `status = "detect_only"`.
4. **Strict Privacy & Consent:** Never collect or publish IMEI, Android ID, `ro.serialno`, MAC addresses, or local username paths. Always show the user the exact Issue body, PR body, or `git diff` and wait for explicit confirmation before running `gh issue create`, `git push`, or `gh pr create`.
5. **Respect Device & OS Controls:** Never attempt to bypass ADB authorization dialogs, OEM USB install restrictions (`INSTALL_FAILED_USER_RESTRICTED`), or Android sandbox boundaries; instruct the user to tap confirmation on their phone screen instead.

## Standard Verification Gates

```bash
git diff --exit-code -- crates/voice-contract/
python3 scripts/gen_soc_arches_header.py --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p voice-hal --features device-probe
pytest -q tools/qtts-packer/tests tools/qnn-locdit-export/test_compile_htp_offline.py scripts/tests/test_verify_npu_summary.py
```
