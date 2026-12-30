# VoxCPM2 Quantization Recipes <a name="voxcpm2-&#x91CF;&#x5316;&#x914D;&#x65B9;"></a>

[Xiaomi 15 ModelPack v3](voxcpm2-v3.toml) is the first historical baseline. It pins `v79`, KV 512, B1/B4, single-lane 16-token prefill, and Q8 embeddings. LM Q/K/O, gate, and up use INT4; V and down use INT8; Base LM layers 2 and 27 keep `down` in floating point. LocDiT uses W8 and LocEnc uses W4; see the recipe for floating-point exceptions. Layer indices are zero-based. Float exceptions describe the exported graph; actual execution precision is determined by the backend.

## Reproducing the Original Pack <a name="&#x590D;&#x523B;&#x539F;&#x5305;"></a>

Final assets in the [lockfile](voxcpm2-v3.lock.json) came from the signed APK. Digests for the source model, calibration cache, and ONNX files come from surviving build directories—a retrospective inventory. The old APK did not record its full export chain, so identical binary reproduction from those inputs cannot be proven. Archive the original APK separately, and never commit weights or signing keys to the repository.

Run from the repository root. Use Python 3.11+; see the [Android build guide (ZH)](../../docs/BUILD_APK.zh-CN.md) for the packaging environment. Point `APK` at the original file. The extraction directory must not exist yet.

```bash
APK=dist/release/v3-voxcpm2-npu-v79-model-pack/bellbird-model-v3-sd8elite-v79.apk
DIR=target/reference-v3
python3 tools/qnn-locdit-export/model_recipe.py --recipe voxcpm2-v3 \
  --extract-apk "$APK" --out-dir "$DIR"
args=(--profile voxcpm2-npu-v79 --mode bbpack --recipe voxcpm2-v3
      --version v3 --build-number 3 --release-naming --out-dir target/rebuilt-v3
      --model "$DIR/voxcpm2.qtts" --graph-dir "$DIR"
      --bbpack-signing-key /path/to/ed25519_private.pem)
python3 scripts/build-apk.py "${args[@]}" --doctor --json
# Run once ready is true
python3 scripts/build-apk.py "${args[@]}"
```

You can also supply the locked full QTTS and a single compiled graph directory; the packer strips and validates the slim QTTS. Recipe mode checks inputs plus the actually staged 13 graph files, 5 shared weight blobs, model digest, SDK, and KV length, writing both recipe and lock into local `build-receipt.json`. New outputs are Ed25519-signed `.bbpack` archives. This mode reproduces history; it does not claim audio-quality verification for new builds.

## Experiments & New Versions <a name="&#x5B9E;&#x9A8C;&#x4E0E;&#x65B0;&#x7248;&#x672C;"></a>

Replaying v3's LocEnc on the current exporter trips the current numerical gate. Measured raw W4 B1 cosine similarity is `0.99443`, while the threshold requires `> 0.995`. The old LM cache also lacks KV length metadata. Keep the old pack intact and recalibrate using the [standalone candidate](candidates/v3-locenc-mixed.toml). The candidate preserves INT8 protection on LocEnc output and down projections while inheriting v3's float exceptions. Because it also includes LM calibration-pipeline upgrades relative to the old pack, overall differences cannot be attributed solely to LocEnc.

Use an export environment with PyTorch, safetensors, ONNX, ORT, and QNN EP. `HF_DIR` must contain `model.safetensors`, `config.json`, and `tokenizer.json`; `CACHE_DIR` must contain the locked `_calib_v2_cache.npz`. The candidate output directory must not exist yet.

```bash
TOOLS=tools/qnn-locdit-export
python3 "$TOOLS/model_recipe.py" --candidate build/recipes/candidates/v3-locenc-mixed.toml \
  --hf-dir "$HF_DIR" --cache-dir "$CACHE_DIR" --out-dir target/v3-trial-onnx
python3 "$TOOLS/compile_htp_offline.py" --arch v79 --full-npu-b4 \
  --in-dir target/v3-trial-onnx --out-dir target/v3-trial-graphs \
  --model-fp 6e2691e2ae78566b1049c7555a5a1a3a
```

Both commands support `--dry-run`. Step 1 writes `export-receipt.json` only on success. Step 2 uses the current toolchain (QNN 2.53.x; SDK version is extracted straight from compiled artifacts while the historical v3 lock stays untouched), checks every input against the receipt, and writes provenance into `htp_manifest.json`. B4 decode graphs derive from single-step graphs; each LM shard shares one weight blob, and LocDiT and LocEnc each share one. `prefill_tokens` denotes prefill length and is unrelated to floating-point precision.

Newly compiled artifacts may shift due to graph names, toolchain, or compilation changes. Preserve candidate receipts and full artifacts, and complete layer-diff, listening, sustained-playback underrun, and power checks before reviewing a new ID and lockfile. Do not rewrite the v3 lock to silence verification errors. Legacy B1 or bundled builds without a recipe carry no baseline-consistency guarantee. Updating Core requires no recipe changes.

## Candidate Packaging & Receipts <a name="&#x5019;&#x9009;&#x6253;&#x5305;&#x548C;&#x56DE;&#x6267;"></a>

Only recipes registered under `candidates/` may be packaged by name. In 4-lane mode, the compiler requires a full export receipt verifying names and digests of all ten inputs. Candidate packaging validates backend, SDK, all graphs, and weights against the compile manifest so experimental directories cannot be mixed. The example below runs only a preflight check with a fresh test version and isolated output directory; it does not touch the phone.

```bash
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --mode bbpack \
  --recipe v3-locenc-mixed --graph-dir target/v3-trial-graphs \
  --model "$DIR/voxcpm2.qtts" --version v4 --build-number 4 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --out-dir target/v3-trial-pack --doctor --json
```

Legacy `v79` ModelPack `--full-npu-b4` selects `voxcpm2-v3` by default. Standard B1 builds are unchanged. Digests guard against accidental file mixing; export and compile receipts must originate from trusted build environments and cannot serve as third-party signing credentials.

## Cross-Device Planning <a name="&#x8DE8;&#x8BBE;&#x5907;&#x89C4;&#x5212;"></a>

Device capabilities come from the SoC registry and existing build profiles. The `profile` field inside the archived v3 TOML exists solely to identify the original asset; it is stripped from quantization policy on load while preserving the original recipe file and digest. Identical policies are reused across architectures, while compiled weights and graphs must be verified per target.

```bash
for arch in v79 v81; do
  for recipe in voxcpm2-v3 v3-locenc-mixed; do
    python3 scripts/build-apk.py --no-local-config --mode bbpack \
      --profile "voxcpm2-npu-$arch" --recipe "$recipe" \
      --version v3 --build-number 3 --release-naming --plan --json
  done
done
```

Inspect `policy_sha256`, `precision`, `target_arch`, `soc_model`, and `archive` inside `quantization_plan`. `precision` reflects the export policy's default bitwidths and exceptions—it does not prove device instruction precision. LocEnc's `expected_float_down` checks calibration output only. Only the original `v79` + standard `v3` pair uses the archived lock. Every other combination is treated as a candidate requiring matching target arch, SoC compile ID, SDK, export receipt, and artifact digests. When switching targets, switch `--arch` in the compile command too and use a separate directory. `--plan` validates configuration only; it implies neither numerical gate nor real-device acceptance.

Candidates default to `dist/candidates`, isolated by profile, version, recipe ID, policy digest, and build number. Explicit `--out-dir` also appends those subdirectories. APK filenames include the candidate marker, while the Android package name stays fixed per profile—installing a candidate for the same target overwrites the original model and cannot coexist side-by-side. External releases must pick a new version; never ship test packs directly.

Prefill export compares against 16 single-step runs on ONNX Runtime CPU, then decodes once more using each side's KV cache. Current checks measure per-position hidden-vector and per-head KV relative L2 with empirical ceilings of `0.10` and `0.15` respectively, derived from v3 host samples. This check does not replace target-NPU listening and performance validation.

New candidate export receipts must include digests for all six LM files and per-shard PF16 errors; both compiling and packaging enforce this. Legacy candidate receipts lacking this evidence must be regenerated. The original `v79` archive follows its own locked asset path and does not retroactively claim historical numerical acceptance.

## Maintenance Boundaries <a name="&#x7EF4;&#x62A4;&#x8FB9;&#x754C;"></a>

- Change chip identity and QNN compile IDs only in the [SoC registry](../../crates/voice-hal/soc_registry.toml). The [target resolver](../../tools/qnn-locdit-export/qnn_targets.py) serves both compiling and packaging. Arch profiles use default IDs. If one arch needs a distinct ID, set the profile ID to `voxcpm2-npu-<registry-id>` and pass the same `--profile` and `--arch` on the compile side. The explicit chip must belong to that arch and have an existing compat or verified record. This selection does not relax original hardware capability limits.
- Maintain base graph names only in the [Full-NPU template](../profiles/_voxcpm2_qnn_full.toml). The [layout module](../../tools/qnn-locdit-export/voxcpm_layout.py) derives B4 graph names plus single-step/prefill inputs, outputs, and shared weight sets from it. The archive lock validates only the original pack, never inferring newly compiled graph sets.
- Recipe IDs are used for lookup and naming. `policy_sha256` covers only normalized effective precisions and exceptions; renaming leaves it unchanged. It does not mean two binaries are identical. Archived TOML, model, and compiled outputs keep their own separate digests.
- Reproduce old packs with `--extract-apk` and the original lock. Re-export with `--recipe` plus a registered baseline or candidate ID; always regenerate the LM calibration cache in a fresh output directory and run current quality checks. `--candidate` can still point to a registered candidate file path. Re-exporting with the original recipe can still trip the LocEnc quality gate and will not auto-relax.
- Pass `--rebuild-recipe` to the packer to force a fresh compile receipt and candidate output directory when rebuilding the original target. Cross-target and candidate recipes default to this behavior. Old commands without that flag still reproduce the original `v79` pack.

To inspect path differences between archival and rebuild using the same policy, run the following (plan only):

```bash
python3 scripts/build-apk.py --no-local-config --profile voxcpm2-npu-v79 \
  --mode bbpack --recipe voxcpm2-v3 --rebuild-recipe --plan --json
```
