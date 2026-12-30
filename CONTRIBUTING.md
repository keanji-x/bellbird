# Contributing to Bellbird <a name="contributing-to-bellbird--&#x53C2;&#x4E0E;-bellbird-&#x8D21;&#x732E;"></a>

Thank you for your interest in contributing to **Bellbird** — a local, offline-first on-device TTS engine focused on **VoxCPM2 2.0B (48 kHz)** NPU & mobile CPU optimization.

Contributions to this open-source project at every level are welcome.

---

## 1. Quick Paths <a name="1-quick-paths--&#x4E09;&#x6863;&#x8D21;&#x732E;&#x8DEF;&#x5F84;"></a>

| Level | Who it is for | Time | Guide |
| :--- | :--- | :---: | :--- |
| **Level 0 — Device Hardware Report** | Anyone with an Android phone (no PC, no ADB, 0 permissions) | ~1 min | Download [Bellbird-Detect.apk](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk) → tap **Run Hardware Detect** → **Copy MD** → open a [Device Hardware Report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml) |
| **Level 1 — SoC Registry & Benchmarks** | Developers adding a new SoC to `soc_registry.toml`, promoting `detect_only → verified`, or updating device benchmarks | ~10–30 min | [docs/CONTRIBUTING_NPU.md](docs/CONTRIBUTING_NPU.md) · [ZH](docs/CONTRIBUTING_NPU.zh-CN.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| **Level 2 — Standalone NPU Plugin (ABI v3)** | Engineers building an isolated backend plugin (`libvoice_plugin_<backend>.so`) for Qualcomm / MediaTek / Exynos / Vulkan / LiteRT | Days | Start from [plugins/voice-plugin-template/](plugins/voice-plugin-template/) and validate with `voice-cli verify-plugin --execute` |

For AI coding assistants or deep codebase architecture onboarding, see [docs/AI_ONBOARDING.md](docs/AI_ONBOARDING.md).

---

## 2. Hard Architecture Rules <a name="2-hard-architecture-rules--&#x6838;&#x5FC3;&#x67B6;&#x6784;&#x7EA2;&#x7EBF;"></a>

All pull requests are expected to uphold these project invariants (enforced automatically by CI and `CODEOWNERS`):

1. **Frozen C-ABI contract (`crates/voice-contract/`)**: The 6-API / 11 `voice_*` C-ABI surface is **frozen**. Do not modify `crates/voice-contract/` unless explicitly coordinated in an architecture discussion first.
2. **Zero vendor SDK contamination in `libvoice_engine.so`**: The core Rust engine and `Bellbird-Detect.apk` must never statically link vendor NPU SDKs (`DT_NEEDED` is restricted to Bionic base libraries, and all `PT_LOAD` segments must be 16 KB page-aligned). Vendor-specific acceleration belongs in standalone ABI v3 dynamic plugins (`libvoice_plugin_<backend>.so`).
3. **Single source of truth for SoCs**: Edit [`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml) instead of hardcoding chip names in Rust or C++. Run `python3 scripts/gen_soc_arches_header.py --check` (or `--write` if adding a new Hexagon arch tier).
4. **Fail-closed safety**: Unknown or conflicting hardware signals must fall back cleanly to CPU rather than guessing an incompatible NPU target.
5. **Privacy & zero permissions in Detect APK**: `Bellbird-Detect.apk` must keep **zero Android permissions** (no `INTERNET`) and never collect IMEI, Android ID, serial numbers, or MAC addresses.

---

## 3. Local Verification Before Opening a PR <a name="3-local-verification-before-opening-a-pr--&#x63D0;&#x4EA4;&#x524D;&#x672C;&#x5730;&#x68C0;&#x67E5;"></a>

```bash
# 1. Verify soc_registry.toml -> voice_soc_arches.h sync
python3 scripts/gen_soc_arches_header.py --check

# 2. Rust lint & tests (including voice-probe leaf crate)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=2
cargo test -p voice-probe -- --test-threads=2

# 3. Python tests
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/qtts-packer/tests \
  tools/qnn-locdit-export/test_compile_htp_offline.py \
  scripts/tests/test_verify_npu_summary.py

# 4. Template plugin & ABI v3 compliance check (if touching HAL/plugin code)
./plugins/voice-plugin-template/build.sh --target host
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute --json
```

If you modify `tools/detect-app/` or `crates/voice-probe/`, also run `./tools/detect-app/build.sh` (which runs automatically in the `Android Detect APK` GitHub Actions workflow).

---

## 4. Pull Request Workflow <a name="4-pull-request-workflow--pr-&#x6D41;&#x7A0B;"></a>

1. Fork the repository and create a topic branch from `main` (direct pushes to `main` are protected).
2. Keep PRs focused and fill in the [Pull Request template](.github/pull_request_template.md).
3. Wait for the required `CI` check (`Registry, Rust, Python & Plugin ABI v3`) to pass and address review comments.
4. For security vulnerabilities, **do not open a public Issue or PR** — follow [SECURITY.md](SECURITY.md).
5. All community interactions are governed by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## 5. Licensing & Contribution Terms <a name="5-licensing--contribution-terms--&#x8BB8;&#x53EF;&#x8FB9;&#x754C;&#x4E0E;&#x8D21;&#x732E;&#x6388;&#x6743;"></a>

Bellbird uses a two-tier directory license within this repository:

- **Core engine, plugins, tools, and scripts** (`crates/`, `plugins/`, `tools/`, `scripts/`, `docs/`): licensed under the **[Apache License 2.0](LICENSE)**. Contributions to these directories are submitted under Apache License 2.0 (Section 5).
- **Client application (`app/`)**: publicly available under the **[PolyForm Noncommercial License 1.0.0](app/LICENSE)** (see also [app/NOTICE](app/NOTICE) and [TRADEMARKS.md](TRADEMARKS.md)). Personal study and building APK/IPA binaries for your own noncommercial use are welcome; commercial use or republishing `app/` on commercial app stores without permission is not permitted.

**Contributions to `app/` (Inbound License Grant):**

You retain copyright in your contributions. No separate offline CLA is required. Because `app/` is distributed publicly under a noncommercial license while official Bellbird releases may also be distributed commercially (including via the Apple App Store, Google Play, or other official channels), by submitting a pull request or patch to `app/` you represent that you have the right to submit it and grant the Bellbird project maintainers a **perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable, sublicensable** copyright and patent license to use, modify, reproduce, publicly display, and distribute your contribution (including in official commercial releases and official commercial distribution channels such as the Apple App Store and Google Play), while public repository distribution remains under `app/LICENSE` (or a more permissive open-source license if the maintainers later relicense `app/`).
