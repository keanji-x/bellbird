# Bellbird (`app/`) — Minimal Single-Page Flutter UI + Pure Native Android TTS Shell <a name="bellbird-app--&#x6781;&#x7B80;&#x5355;&#x9875;-flutter-ui--&#x7EAF;&#x539F;&#x751F;-android-tts-&#x58F3;"></a>

This directory houses all Bellbird app-side code and strictly adheres to the [frozen 6-API contract](../crates/voice-contract/include/voice_engine.h):

- **Pure native background iron law**: `BellbirdTtsService` ([BellbirdTtsService.kt](android/app/src/main/kotlin/io/bellbird/tts/BellbirdTtsService.kt)) **never boots the Flutter Engine** during screen-off audiobook playback; it calls Rust `libvoice_engine.so` directly via `EngineBridge` + `libvoice_jni.so` (9.6 KB `DirectByteBuffer` zero-copy).
- **Single-page preview** uses a dark Morandi palette. Swiping left/right or tapping prev/next on the home screen persists the selected voice. Tapping the title opens the list; tapping any row switches, saves, and plays. Tapping the active row again pauses or resumes. Collapsing the sheet preserves both the selection and playback state.
- **Zero-copy model discovery**: `build.gradle.kts` sets `androidResources { noCompress += "qtts" }`; CPU-only variants use `useLegacyPackaging = false`, while accelerator-plugin variants enable extraction so `libvoice_plugin_*.so` can be discovered (all 16 KB page-aligned). `EngineBridge` prefers zero-copy `mmap` of bundled `assets/*.qtts` (VoxCPM2 2.0B) via `AssetFileDescriptor`, falling back to app-private external storage `getExternalFilesDir("models")/*.qtts`. For profile-driven packaging, run `python3 scripts/build-apk.py` from the repo root (see [APK Build Guide (ZH)](../docs/BUILD_APK.zh-CN.md)).

## Build & Verify <a name="&#x6784;&#x5EFA;&#x4E0E;&#x6821;&#x9A8C;"></a>

```bash
# 1. Build arm64-v8a Rust libvoice_engine.so + C JNI libvoice_jni.so (16 KB page-aligned)
./scripts/build_native.sh

# 2. Static analysis & widget unit tests
flutter analyze
flutter test

# 3. Build arm64-v8a Android APK
flutter build apk --debug --target-platform android-arm64
```

## Android Spoken Text <a name="android-&#x6717;&#x8BFB;&#x6587;&#x672C;"></a>

System TTS and in-app preview share [spokenText](android/app/src/main/kotlin/io/bellbird/tts/speech/SpokenText.kt) before entering JNI. The Android side handles only safe UTF-16 grapheme-cluster slicing (advancing to the next complete character if an offset lands inside a combining mark or surrogate pair) and fast short-circuiting for pure-symbol/emoji/keycap text (aligned with Rust UAX #44 `Letter|Number`, avoiding 1.5 GB model initialization). All text preprocessing (emojis, invisible chars, URLs, Markdown, 4-level pause normalization, and verbalization) converges in Rust `voice-models::text_frontend`; the JNI bridge converts UTF-16 to standard UTF-8 so supplementary-plane characters pass through safely, and the preview player treats normal zero-byte EOF (e.g., URL-only input) as clean completion.

The [device regression harness](../tools/resident/DeviceSpokenText.kt) compiles alongside the Android shell's Kotlin sources and uses `app_process` with a standalone mock engine to verify slice offsets, empty-request callbacks, and standard UTF-8 JNI pass-through. It emits no audio. Do not bundle the test mock `.so` into release packages.

## Maintaining the Preview Page <a name="&#x7EF4;&#x62A4;&#x8BD5;&#x542C;&#x9875;"></a>

- [BraunVoiceHome](lib/shell/braun_voice_home.dart) manages platform events, foreground/background transitions, voices, and playback state. [VoiceHeader](lib/shell/voice_header.dart) and [PlayerControls](lib/features/tts_reading/player_controls.dart) emit actions via callbacks. Switching voices reuses existing Android preference keys and never alters the system TTS engine.
- [PassageTimeline](lib/features/tts_reading/passage_timeline.dart) caches each line's UTF-16 start offset whenever the passage changes. The cursor divides evenly across lines, while Android preview seeks by character ratio across the full text. When changing line-splitting logic, also check [progress conversion tests](test/passage_timeline_test.dart) and slicing in [PreviewPlayer](android/app/src/main/kotlin/io/bellbird/tts/speech/PreviewPlayer.kt).
- [Voice list](lib/features/tts_reading/voice_list_sheet.dart), [excerpt editor](lib/features/tts_reading/excerpt_editor_sheet.dart), and [reading settings](lib/shell/reading_settings_sheet.dart) share [SheetContainer](lib/core/design/sheet_container.dart). [Voice selection tests](test/voice_selection_test.dart) cover first load, save-callback ordering, and small-screen large-font layouts.
- [ReadingWindow](lib/features/tts_reading/reading_window.dart) handles highlighting, scrolling, and fade edges. The UI follows estimated progress returned by the engine; actual speech cadence may drift slightly from the highlight.

Running `flutter test test/stories/smoke_stories_test.dart` inside `app/` executes the 3 core smoke stories—cold-start onboarding, TTS reading, and Infinity FM—without disk writes. To export screenshots for review, set `BELLBIRD_STORY_SHOTS=1` (optional `BELLBIRD_STORY_OUT_DIR=<dir>`, default `build/stories/`), rendering 2.0x PNGs, `index.json`, and static `storyboard.html` from the real `BellbirdApp`. Tests cover 392 × 872 dp standard and 320 × 640 dp / 1.35x narrow screens, preferring Noto Sans CJK Regular/Bold under `/usr/share/fonts/opentype/noto/` on Linux (falling back gracefully if absent).

## Preview & Single-Voice Mode <a name="&#x8BD5;&#x542C;&#x4E0E;&#x5355;&#x97F3;&#x8272;&#x9884;&#x89C8;"></a>

The top-right corner displays global engine status: a solid lightning bolt for NPU and a square chip for CPU; tap for details. Status comes from native `htpActive`, refreshed on init, foreground resume, and home preview events. Hidden when no model is ready or on legacy interfaces lacking that field. NPU acceleration still allows CPU participation; the badge does not report utilization or per-op placement.

Home preview always plays at 1× native rate, ignoring legacy saved speed settings. On single-voice models, the bottom deck shows edit, play, and settings; on multi-voice and role modes, settings sits in the top-right corner.

[Playback state tests](test/preview_phase_test.dart) cover waiting, cancel, retry on failure, and stale request callbacks. Every preview carries a unique `requestId`. Tapping again during preparation cancels. Only after Android pre-buffers, calls `AudioTrack.play()`, and confirms playback state does Flutter show pause and acoustic-grille animation. That signal cannot confirm whether the device is muted or the speaker is physically audible.

To inspect screenshots visually, run `BELLBIRD_STORY_SHOTS=1 flutter test test/stories/smoke_stories_test.dart` and open the generated `storyboard.html`.

## Enabling System TTS <a name="&#x7CFB;&#x7EDF;&#x6717;&#x8BFB;&#x542F;&#x7528;"></a>

[ReadingSetupState](lib/core/platform/models/reading_setup.dart) separates the default system engine, last settings jump, and transient success banner. Android records guide completion only when settings is actually opened. Normal foreground resume refreshes status; success displays only when Bellbird is confirmed selected and ready after an explicit setup action. Whether third-party reader apps actually invoke system TTS still requires real-device verification.

[Flow tests](test/reading_setup_test.dart) simulate direct system settings jumps, manual search, launch failures, read errors, and external engine switches. On-device validation should also confirm OEM settings page names, background keep-alive paths, and audible playback inside third-party apps.

## Voice Notes & Roles <a name="&#x58F0;&#x97F3;&#x7B14;&#x8BB0;&#x4E0E;&#x89D2;&#x8272;"></a>

VoxCPM2 (with native style control) uses the [role list](lib/features/tts_reading/voice_list_sheet.dart). Tapping a row switches, saves, and speaks; tapping "New" in the top-right opens [Voice Notes](lib/features/voice_studio/role_editor.dart). Models without style control keep the standard voice list. The import entry appears only when the model supports audio encoding.

- [RoleApi](lib/features/voice_studio/role_api.dart) separates preset IDs from synthesis voice IDs. A role may hold text style, reference audio, or both. The editor previews using distinct negative request IDs; tapping a sentence rotates phrasing and tapping the waveform controls playback. Drafts never switch the active role. Saving a new role selects it automatically (auto-generating a name if blank). Editing another role preserves the current selection.
- [RoleMedia](android/app/src/main/kotlin/io/bellbird/tts/roles/RoleMedia.kt) uses Android's system file picker to load video or audio and extract the first supported audio track. Long assets seek in ~30-second windows; decode precision and formats depend on the device. Flutter receives only filename, duration, and waveform peaks. Consent must be confirmed before trimming; lower layers still filter for valid speech. Importing requires no microphone permission.
- After confirming a trim, the native layer first creates a previewable local voice. Unreferenced editor voices are reclaimed when the editor closes and on startup. Duplicating a role shares the same voice. Saving retains only voice features and style without copying the full source file; to re-trim a saved role, pick the source file again.
- [VoicePreferences](android/app/src/main/kotlin/io/bellbird/tts/speech/VoicePreferences.kt) persists the active role together with its voice ID. Up to 24 user roles are allowed with no auto-eviction. Names cap at 24 Unicode code points and descriptions at 64 code points (models enforce their own token budgets separately). Deleting the active role reverts to "Standard Natural."
- Run `flutter test` for role and import regressions; tests use mocked platform events and reference tracks covering import consent, failure retry, duplicate/delete, draft revert, narrow screens, and long-clip selection. Real-device testing must additionally verify track decoding, clone quality, restart persistence, system service playback, and cross-model compatibility.

## Licensing & Distribution Boundary <a name="&#x8BB8;&#x53EF;&#x4E0E;&#x5206;&#x53D1;&#x8FB9;&#x754C;"></a>

Code in this directory (`app/`) is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) (see [NOTICE](NOTICE) and root [TRADEMARKS.md](../TRADEMARKS.md)): personal study, modification, and self-compiled APK/IPA builds for your own noncommercial use are permitted; commercial use or publishing to commercial app stores (e.g., Apple App Store, Google Play) requires prior written permission from the maintainers. Contribution terms for pull requests to this directory are in root [CONTRIBUTING.md](../CONTRIBUTING.md).
