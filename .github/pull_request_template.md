## Summary <a name="summary--&#x53D8;&#x66F4;&#x8BF4;&#x660E;"></a>

<!-- Briefly describe what this PR adds or fixes. -->

### PR Type <a name="pr-type--&#x53D8;&#x66F4;&#x7C7B;&#x578B;"></a>
- [ ] **New / Updated SoC in `crates/voice-hal/soc_registry.toml`** (`detect_only` entry or `soc_ids` backfill)
- [ ] **Level 1 SoC Promotion** (`detect_only` / `compat` -> `verified`, with real-device evidence)
- [ ] **Level 2 Standalone Accelerator Plugin** (`plugins/voice-plugin-<backend>/`, ABI v3)
- [ ] **Core Engine / Android App / Docs / Tooling**

---

## Hardware & Verification Evidence <a name="hardware--verification-evidence--&#x5B9E;&#x673A;&#x4E0E;&#x9A8C;&#x8BC1;&#x8BC1;&#x636E;"></a>

<!-- For SoC or NPU PRs, paste your Bellbird-Detect.apk Markdown report, scripts/contrib-npu-verify.sh verify-summary.md, or voice-cli verify-plugin output. -->

```markdown
(Paste report or N/A)
```

---

## Checklist <a name="checklist--&#x95E8;&#x7981;&#x68C0;&#x67E5;"></a>

- [ ] **Frozen C-ABI Contract:** `crates/voice-contract/` has **0 changes** (6-API, 11 `voice_*` symbols + `bellbird_stream_enable_audiobook`).
- [ ] **SoC Registry Sync:** `python3 scripts/gen_soc_arches_header.py --check` passes (run `--write` first if you added a new `[[hexagon_arch]]`).
- [ ] **Only Verified `soc_ids`:** Any numeric `soc_ids` in `soc_registry.toml` come from real-device `Bellbird-Detect` output or Linux `qcom,ids.h` (otherwise left as `[]`).
- [ ] **Rust Gates:** `cargo clippy --workspace --all-targets -- -D warnings` & `cargo test -p voice-probe` pass.
- [ ] **Plugin Compliance (if Level 2):** `libvoice_engine.so` stays free of vendor NPU SDKs; `voice-cli verify-plugin <plugin.so>` passes (16 KB aligned, ABI v3 `*_v3` symbols).
- [ ] **Contribution Terms:** I confirm my contribution complies with [`CONTRIBUTING.md`](../CONTRIBUTING.md#5-licensing--contribution-terms--%E8%AE%B8%E5%8F%AF%E8%BE%B9%E7%95%8C%E4%B8%8E%E8%B4%A1%E7%8C%AE%E6%8E%88%E6%9D%83) (Apache-2.0 for core/plugins/tools; inbound license grant for `app/`).
