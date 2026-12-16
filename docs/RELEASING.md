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

## One download set

Edit [release-manifest.json](../build/release-manifest.json). Each channel pairs its own
`core_qcom` with one `model_vNN` per supported architecture. Only stable includes Detect.
Previews require an explicit `-rc.N` tag and GitHub prerelease status. Never select a model
by the latest tag alone. Keep unchanged model tags when updating Core.

Use [registry IDs](../crates/voice-hal/soc_registry.toml) for devices. Group IDs with
`also` only when the same recommendation applies. Use `device.zh` and `device.en` for the exact tested device. Set `device.verified`
only for confirmed hardware with a verified registry entry. A community `device.issue`
alone is a community report, not a project test. Omit `device` to leave the cell blank. A prior test
does not certify a new pair. Mark retired routes `unsupported: true` to keep old links
informative without recommending a package. README sizes use decimal MB and GB.
Set `downloads` to the single set shown by both READMEs and the website. A preview
selection does not change GitHub Latest or verify a device. The release pages continue
to use their own matched files. Keep the upgrade warning and pending-test notice.

[Phone search](../build/phones.json) maps exact models and series variants to registry IDs.
Add aliases, a specification link, and an icon under `site/icons`. Split variants across
entries when chipsets differ. Regenerate releases.js with the catalog command below.

Write a short bilingual summary per active tag in `notes`. Include any shared preview
limitations in `preview_warning`. Keep historical tags outside the active catalog when
retired. When only part of a model release remains recommended, add its tag to the
optional top-level `frozen` array and remove its summary from `notes`. The old Release
keeps its previous description while remaining APKs still receive integrity checks.
Use a fresh output directory for each review. The generator manages entire titles and bodies of active releases. Review changes
before publishing them. Save any hand-written information worth retaining in the catalog.

## Review and publish

```sh
python3 scripts/release_catalog.py --refresh --notes-dir dist/release-notes
pytest -q scripts/test_release_catalog.py
python3 scripts/release_catalog.py --refresh --check
```

Compare the refreshed metadata with the signed artifacts. Refresh reads GitHub metadata
and checks that checksum files exist. It cannot verify APK signatures or hardware.
Offline CI checks the generated README tables and site/releases.js. Inspect both languages
and check that unavailable devices never receive a mismatched APK.

After approval, use the generated JSON for the intended release ID only. The JSON contains
only the title and body. Do not change assets, tags, prerelease state or Latest in this step.

```sh
gh api --method PATCH "repos/keanji-x/bellbird/releases/$RELEASE_ID" \
  --input "dist/release-notes/$TAG.json"
python3 scripts/release_catalog.py --check-live
```

The live check compares all active titles, bodies, asset hashes, sizes and channels with
the catalog. Merge the reviewed changes and deploy the matching site snapshot to
`gh-pages`. Confirm the public download page uses the same catalog after deployment.
