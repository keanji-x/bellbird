## Summary / 变更说明

<!-- Briefly describe what this PR adds or fixes. -->

### PR Type / 变更类型
- [ ] **New / Updated SoC in `crates/voice-hal/soc_registry.toml`** (`detect_only` entry or `soc_ids` backfill)
- [ ] **Level 1 SoC Promotion** (`detect_only` / `compat` -> `verified`, with real-device evidence)
- [ ] **Level 2 Standalone Accelerator Plugin** (`plugins/voice-plugin-<backend>/`, ABI v3)
- [ ] **Core Engine / Android App / Docs / Tooling**

---

## Hardware & Verification Evidence / 实机与验证证据

<!-- For SoC or NPU PRs, paste your Bellbird-Detect.apk Markdown report, scripts/contrib-npu-verify.sh verify-summary.md, or voice-cli verify-plugin output. -->

```markdown
(Paste report or N/A)
```

---

## Checklist / 门禁检查

- [ ] **Frozen C-ABI Contract:** `crates/voice-contract/` has **0 changes** (6-API, 11 `voice_*` symbols + `bellbird_stream_enable_audiobook`).
- [ ] **SoC Registry Sync:** `python3 scripts/gen_soc_arches_header.py --check` passes (run `--write` first if you added a new `[[hexagon_arch]]`).
- [ ] **Only Verified `soc_ids`:** Any numeric `soc_ids` in `soc_registry.toml` come from real-device `Bellbird-Detect` output or Linux `qcom,ids.h` (otherwise left as `[]`).
- [ ] **Rust Gates:** `cargo clippy --workspace --all-targets -- -D warnings` & `cargo test -p voice-probe` pass.
- [ ] **Plugin Compliance (if Level 2):** `libvoice_engine.so` stays free of vendor NPU SDKs; `voice-cli verify-plugin <plugin.so>` passes (16 KB aligned, ABI v3 `*_v3` symbols).
- [ ] **Contribution Terms:** I confirm my contribution complies with [`CONTRIBUTING.md`](CONTRIBUTING.md#5-licensing--contribution-terms--许可边界与贡献授权) (Apache-2.0 for core/plugins/tools; inbound license grant for `app/`).
