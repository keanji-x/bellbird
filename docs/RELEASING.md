# Bellbird releases

Use the [APK build guide](BUILD_APK.md) and [release catalog](../build/release-manifest.json).
The legacy `scripts/release.sh` targets older engines. Keep it out of the VoxCPM2 release process.

| Component | Stable tag | When to ship | Latest |
|---|---|---|---|
| Core | `vX.Y.Z` | Engine, UI or vendor runtime changes | Yes |
| Model packs | `model-vN` | New weights, graphs or chipset targets | No |
| Detector | `detect-vX.Y.Z` | Hardware detection changes | No |

A model release includes only changed APKs. Other targets keep their existing tags.
Track Android version codes per package, independently of recipe IDs and release tags.

## Publish

1. Build signed APKs from a recorded commit. Check actual package IDs, signing certificates,
   increasing version codes (including distributed test builds) and supported upgrade paths.
   Keep the model APK data-only. Test fresh installation, upgrades with existing voices,
   offline playback and the [non-CPU verification procedure](AI_ONBOARDING.md) on target devices.
2. Create a draft with the APKs and SHA256SUMS.txt (Bellbird-Detect.apk.sha256 for Detect).
   Compare the published files against the signed artifacts and checksums before recommending.
   Keep experimental builds in prereleases. Never replace an existing asset in place.
3. Set Latest only for a stable Core. Preserve older releases for existing links.
   If an upgrade is faulty, withdraw the recommendation and ship a fixed build with a higher
   version code. Android users may be unable to install an older build in place.

## Update recommendations

Edit the asset tag and filename and the matching device references in the catalog.
Use IDs from [soc_registry.toml](../crates/voice-hal/soc_registry.toml). Each download route
represents one target. Use `also` for other SoC IDs on that route only if the same recommendation applies to all of them. Leave both core and model absent for unpublished targets.
Record actual device history in both languages. Keep roadmap priorities in the READMEs.

```sh
python3 scripts/release_catalog.py --refresh
python3 scripts/release_catalog.py --refresh --check
pytest -q scripts/test_release_catalog.py
```

Refresh reads public GitHub metadata with gh. Review sizes and hashes against local signed
artifacts. It checks that checksum files exist but does not verify APK signatures or run
device tests. CI uses offline `--check` to detect drift in site/releases.js and both README
tables. Test the download guide in both languages before merging. Never publish local build
receipts or device identifiers.

## Release notes template

- Audience and supported chipsets
- Upgrade instructions including any required model or Core update
- First installation via the [download guide](https://keanji-x.github.io/bellbird/download.html)
- User-visible changes
- Tested devices, exact Core and model versions, backend and known limitations
- APKs, checksums and changelog
