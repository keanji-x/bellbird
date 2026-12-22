# Bellbird releases (`v0.4.0+`)

Use the [APK build guide](BUILD_APK.md), [release manifest](../build/release-manifest.json), and [`scripts/release_catalog.py`](../scripts/release_catalog.py).
Legacy dual-APK ModelPack publishing and `scripts/release.sh` are retired.

## Distribution architecture

| Channel | Contents | Notes |
|---|---|---|
| **GitHub Releases** | APKs only: `bellbird-<ver>-qcom-arm64.apk`, `Bellbird-Detect.apk`, `SHA256SUMS.txt` (`Bellbird-Detect.apk.sha256` for Detect) | Never attach `.bbpack` archives or legacy ModelPack APKs |
| **GitHub Pages** | Static download/demo site + lightweight `models.json` | Deployed from `main:site/` via `.github/workflows/deploy-pages.yml` (`actions/deploy-pages`) |
| **ModelScope (CN)** | Ed25519-signed `.bbpack` models + `models.json` | `https://modelscope.cn/models/KeanjiX/bellbird` |
| **Hugging Face (Global)** | Ed25519-signed `.bbpack` models + `models.json` | `https://huggingface.co/xiejiann/bellbird` |

Users follow one path: **install 1 Qualcomm multi-arch Core APK → open Bellbird → choose a model and download its `.bbpack` in-app (ModelScope CN, Hugging Face Global, or Local Folder) → set Bellbird as Android's preferred TTS engine.**

| Component | Tag format | When to ship | GitHub Latest |
|---|---|---|---|
| Core APK | `vM.m.p` (stable) / `vM.m.p-rc.N` (preview) | Engine, UI, plugin, or vendor runtime changes | Stable only |
| Detector APK | `detect-vM.m.p` | Hardware detection changes | No |
| Models (`.bbpack`) | Versioned in `models.json` (VoxCPM2 2.0B, Ming 3.0 TTS 0.5B) | New weights, graphs, or SoC targets | N/A (off GitHub Releases) |

## Hardware support policy

- **Supported (native `W4A16`)**: `v85` (Snapdragon 8 Elite Gen 6 / Extreme Gen 6), `v81` (Snapdragon 8 Elite Gen 5), `v79` (Snapdragon 8 Elite), `v75` (Snapdragon 8 Gen 3), `v73` (Snapdragon 8 Gen 2). Snapdragon 8s Gen 3/4 and 7+ Gen 3 remain `detect_only` until real-device `soc_id` verification passes.
- **Explicitly unsupported**: `v69` (Snapdragon 8+/8 Gen 1 and earlier, lacks native `W4A16`) and pure-CPU generic distribution buckets.
- **MediaTek Dimensity (e.g. 9400+)**: NeuroPilot SDK is closed-source (NDA-gated) and `libneuron*_adapter*.so` is not exposed to third-party apps on tested devices; planned separately via Vulkan Compute GPU.

## Automatic monotonic `versionCode`

`scripts/release_catalog.py:derive_version_code_from_tag()` deterministically maps every `v0.4.0+` Core tag to a strictly increasing Android `versionCode`:

- `vM.m.p-rc.N` (`1 <= N <= 98`) → `M * 1_000_000 + m * 10_000 + p * 100 + N` (e.g. `v0.4.0-rc.1` → `40001`)
- `vM.m.p` → `M * 1_000_000 + m * 10_000 + p * 100 + 99` (e.g. `v0.4.0` → `40099`)

Omit `--build-number` when calling `scripts/build-apk.py` so the canonical value is derived automatically. For `v0.4.0+` Core entries in `build/release-manifest.json`, `version_code` is mandatory and must match the derived value. `--doctor` verifies that the build's `versionCode` is at least `max(derived_vc, max_published_core_version_code)` from `build/release-manifest.json` (unless `--allow-downgrade` is passed), while `release_catalog.py` enforces exact `version_code` derivation and `preview > stable` monotonicity.

## Publishing workflow

### 1. Build and verify the Core APK (and Detect when changed)

1. Build `voxcpm2-core-qcom` from a recorded commit (see [BUILD_APK.md](BUILD_APK.md#track-2-build-the-qualcomm-multi-arch-core-apk-voxcpm2-core-qcom)).
2. Verify release gates in `build-receipt.json`: 16 KB alignment (`zipalign -P 16`), release signature (non-debug), zero `QUERY_ALL_PACKAGES`, zero `.qtts` / `.ctx.onnx`, all expected multi-arch Hexagon Stub/Skel pairs present, and exact `versionCode`.
3. Test fresh install, upgrade preserving existing voices, offline playback, in-app `.bbpack` download/import, and the [non-CPU verification procedure](AI_ONBOARDING.md) on target hardware.
4. Create a draft GitHub Release containing only `bellbird-<ver>-qcom-arm64.apk` and `SHA256SUMS.txt` (or `Bellbird-Detect.apk` and `Bellbird-Detect.apk.sha256` for Detect). Compare the uploaded files and `SHA256SUMS.txt` contents against your local signed artifacts, then **publish** the release (mark `-rc.N` builds as prereleases; set **Latest** only for stable Core releases) before running `--refresh`, because `--refresh` intentionally rejects draft releases. Never overwrite an existing asset in place.

### 2. Build, sign, and publish `.bbpack` models + `models.json`

1. Package and Ed25519-sign each target archive with `scripts/build-apk.py --profile <profile-id> --mode bbpack --release-naming --bbpack-signing-key <key.pem>` (for example `voxcpm2-npu-v79`, `voxcpm2-npu-v75`, `voxcpm2-npu-v81`, `ming-npu-v79`). Verify signatures, per-file SHA-256, and `ZIP_STORED` `.qtts`.
2. Upload `.bbpack` files to both [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird) and [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird).
3. Update **`site/models.json`** and copy it byte-identically to **`app/assets/models.json`** with exact `fileName`, `sizeBytes`, lowercase 64-hex `sha256`, `minAppVersionCode`, `cnPath`, and `intlUrl`. Upload the same `models.json` to both mirrors.

`release_catalog.py` enforces strict `validate_models_catalog()` checks:
- `site/models.json` and `app/assets/models.json` must be byte-identical.
- Allowed HTTPS hosts, safe relative paths, JSON depth/size limits, and duplicate-key rejection must match the Android/Flutter client parser.
- Every published target's `minAppVersionCode` must not exceed the highest published Core `version_code` in `build/release-manifest.json`.

### 3. Sync `build/release-manifest.json` and regenerate assets

**Automated CI/CD sync (preferred):**
- Publishing or editing a `v0.4.0+` Core Release or `detect-vM.m.p` Release triggers [`.github/workflows/sync-release-catalog.yml`](../.github/workflows/sync-release-catalog.yml), which runs `python3 scripts/release_catalog.py --sync-release <TAG> --ignore-unmanaged` + `--check` and opens/updates a PR against `main` updating `build/release-manifest.json`, `site/releases.js`, `README.md`, and `README.zh-CN.md`. (Requires repo setting **Settings → Actions → General → Allow GitHub Actions to create and approve pull requests**.)
- You can also run the exact same sync command locally: `python3 scripts/release_catalog.py --sync-release <TAG>` (followed by editing `notes[<TAG>]` if you want a custom release summary).

Manual schema rules for `build/release-manifest.json`:
- Channels use `stable` (or `archive` for retired pre-`v0.4.0` records) and optional `preview` (`-rc.N` prereleases only). Each channel contains only `core_qcom` (plus `detect` in `stable`/`archive`); legacy `model_vNN` assets and `frozen` arrays are rejected.
- `devices` maps [registry IDs](../crates/voice-hal/soc_registry.toml) (grouped via `also` only when the same route applies). Only Qualcomm native-`W4A16`, non-`detect_only` entries may be marked supported; set `unsupported: true` for `v69` and non-Qualcomm routes (such as `mt6991`).
- Set `device.verified: true` only for confirmed project hardware tests backed by a `verified` registry entry. A community `device.issue` without `verified` renders as a community report.
- Provide concise bilingual summaries in `notes` for every active tag, plus `preview_warning` for shared `-rc.N` caveats and `scope` for the support-range summary.

### 4. Review, patch GitHub Release notes, and auto-deploy site

```sh
python3 scripts/release_catalog.py --refresh --notes-dir dist/release-notes
pytest -q scripts/tests/test_release_catalog.py
python3 scripts/release_catalog.py --refresh --check
```

`--refresh` reads published (non-draft) GitHub Release metadata, updates APK sizes/digests from the GitHub API, and checks that `SHA256SUMS.txt` (or `Bellbird-Detect.apk.sha256`) exists on the release. It does **not** verify checksum file contents, APK signatures, or real-device NPU behavior — compare those locally against the signed build artifacts before publishing. Offline CI runs `release_catalog.py --check` to verify `README.md`, `README.zh-CN.md`, `site/releases.js`, and both `models.json` copies.

Use a clean `--notes-dir` on each review. After approval, patch only the intended release ID's title and body (this step does not alter assets, tags, prerelease flags, or Latest):

```sh
gh api --method PATCH "repos/keanji-x/bellbird/releases/$RELEASE_ID" \
  --input "dist/release-notes/$TAG.json"
python3 scripts/release_catalog.py --check-live
```

Merging any `site/**` change (including catalog sync PRs) to `main` automatically triggers [`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml), which verifies `release_catalog.py --check` and publishes `main:site/` (including `releases.js` and `models.json`) via official GitHub Pages artifact deployment (`actions/deploy-pages`; requires repo setting **Settings → Pages → Build and deployment → Source: GitHub Actions**). If a published build is faulty, withdraw the recommendation and ship a fixed build with a higher `versionCode` rather than modifying assets in place.
