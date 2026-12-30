# Bellbird Product Architecture & Function-Driven UI/UX Design <a name="bellbird-&#x4EA7;&#x54C1;&#x67B6;&#x6784;&#x4E0E;&#x529F;&#x80FD;&#x4E3B;&#x5BFC;-uiux-&#x8BBE;&#x8BA1;&#x6587;&#x6863;"></a>

> **Perspective**: User + Director
> **Baseline version**: `v0.5.0` architecture evolution phase (synced through Waves 6A–6C: 10-element Braun design system, single unified 8-color OKLCH table, and 8-color twin posters)
> **Core principle**: Function-Driven UI/UX—define user goals, the complete function tree, and runtime capability contracts first, then decide the primary attention budget and widget form for every screen; never cram buttons onto legacy layouts, and never hardcode model ID branches in the frontend.
> **Scope**: Bellbird Android App (Flutter presentation layer + 7-subpackage Kotlin bridge + Rust on-device inference engine), covering the TTS family (VoxCPM2, Ming 3.0) and the endless on-device music radio (ACE Flash / Infinity FM).

---

## 1. Product Positioning & Director's Charter <a name="1-&#x4EA7;&#x54C1;&#x5B9A;&#x4F4D;&#x4E0E;&#x5BFC;&#x6F14;&#x603B;&#x7EB2;"></a>

Bellbird is not a "parameter-panel-stuffed AI demo," but an **offline personal voice and music terminal that fits in your pocket** (visual language paying homage to Dieter Rams / Braun functionalist industrial design and Giorgio Morandi's muted architectural palette).

Directing every screen requires answering three questions:
1. **Entrance motivation (Why is the user here?)**: At the exact second the user taps the app icon, what is the one thing they want to accomplish most?
2. **Primary attention budget (What is the ONLY lead actor on screen?)**: Each frame gets at most one undisputed lead actor (60–70% visual weight); everything else either serves it or tucks into a secondary sheet.
3. **Capability honesty (What can the active model ACTUALLY do?)**: Every control on screen must bind to a real capability of the active model; never render fake buttons for unsupported actions, and always report honest progress during heavy work (download, import, extraction, signature verification, NPU warmup).

### 1.1 Four Typical User Entrance Intents <a name="11-&#x56DB;&#x7C7B;&#x5178;&#x578B;&#x7528;&#x6237;&#x5165;&#x573A;&#x610F;&#x56FE;"></a>

| Persona | Trigger scenario | Core psychological goal | Worst fear in the first 10 seconds |
| :--- | :--- | :--- | :--- |
| **First-time explorer** | Just installed the Core APK; no model on device | Immediately see if their phone is supported; install a model in one tap and hear the first natural sentence or music track | Burning 1.7–4+ GB of data for nothing; download/import appearing frozen at 100% |
| **Daily audiobook listener** | Ready to listen in WeRead / Legado | Hear two lines to confirm the voice sounds pleasant and system TTS is wired up, then switch to background and close their eyes | App shows only a spinner with no explanation; settings entry moves when switching models |
| **Voice/music creator & listener** | Cloning a new persona, or launching Infinity FM offline to listen/bookmark favorite clips | Low-friction entry (zero-prompt one-tap play / 10-second inline recording clone), quick result playback, and WAV export | Being forced to write complex prompts first; TTS and music controls fighting each other |
| **Power user / early adopter** | Switching models (Ming 3.0 / ACE Flash) or testing a new chipset | Run a benchmark to see real RTF / TTFA and verify execution is truly on NPU rather than falling back to CPU | Benchmark crashes; NPU falsely labeled as CPU; long model names overflowing |

---

## 2. Complete Function Tree <a name="2-&#x5B8C;&#x6574;&#x529F;&#x80FD;&#x6811;function-tree"></a>

All screen structures, navigation layers, and component slots derive from the function tree below. Parentheses mark each branch's **runtime capability gate** and **attention tier** (`L1 Main Stage` / `L2 Quick Sheet` / `L3 Management & Tools Page`).

```mermaid
flowchart LR
    Root["Bellbird On-Device Audio Terminal"]

    Root --> F1["F1. Boot, Admission & Install"]
    Root --> F2["F2. Speech Reading & Preview<br/>(modality: tts)"]
    Root --> F3["F3. Voice Studio<br/>(voiceCloning / styleControl)"]
    Root --> F4["F4. System TTS Hosting<br/>(systemTtsEligible)"]
    Root --> F5["F5. Endless On-Device Music · Infinity FM<br/>(modality: music)"]
    Root --> F6["F6. Models, Compute & Self-Verification<br/>(all modalities)"]

    F1 --> F1a["F1.1 SoC probe & admission routing<br/>(supported / unsupported guard / pending-adapt report)"]
    F1 --> F1b["F1.2 Model acquisition & local import<br/>(online mirrors / single-file SAF / ZIP64 >4 GiB)"]
    F1 --> F1c["F1.3 3-stage transparent install feedback<br/>(download/import → extract & verify → load NPU)"]
    F1 --> F1d["F1.4 Cold-start calibration wakeup<br/>(280ms anti-flicker · RT 20 linear scale · UiAppearance direct modality)"]

    F2 --> F2a["F2.1 Streaming preview & follow-along<br/>(borderless bare 48px play button / skip lines / glass cursor)"]
    F2 --> F2b["F2.2 Preview text management<br/>(v4 hairline sheet · multilingual samples / custom text)"]
    F2 --> F2c["F2.3 Voice/role switching & hot-swap<br/>(in-process cross-sample-rate hot-swap / single-voice transparent info)"]

    F3 --> F3a["F3.1 Text-to-Voice Design<br/>(preview & freeze voice)"]
    F3 --> F3b["F3.2 Zero-shot voice cloning<br/>(10s inline recording / audio import & trim)"]
    F3 --> F3c["F3.3 Role asset management<br/>(edit/duplicate/delete/WAV anchor export)"]

    F4 --> F4a["F4.1 Default system TTS setup guide"]
    F4 --> F4b["F4.2 Screen-off & background keep-alive guide<br/>(unrestricted battery / HyperOS autostart)"]
    F4 --> F4c["F4.3 Zero-Flutter pure native background synth"]

    F5 --> F5a["F5.1 Zero-prompt presets & skeuomorphic studio<br/>(editable 7 official + custom FM · 256f/10.24s probe · bracket-free stationery lyrics)"]
    F5 --> F5b["F5.2 NPU‖GPU overlap, dual transitions & resume<br/>(MusicSessionHost · 5-track LRU · ALBUM_BREATHING_GAP / ROLLING_SHORT_SPLICE · ∞ timecode)"]
    F5 --> F5c["F5.3 Library, Walkman & punch-card share poster<br/>(Songs|Lyrics dual-tab library · MediaSession · thermal backoff · QR-free optical decode)"]

    F6 --> F6a["F6.1 Local model store & 1C eyebrow<br/>(installed/available mutual exclusion / 2-row anti-overflow / 1-tap hot-swap)"]
    F6 --> F6b["F6.2 Compute truth badge<br/>(single bolt NPU / chip CPU · never fake unknown)"]
    F6 --> F6c["F6.3 Dual-modality benchmark<br/>(TTS RTF & Music RTF · share)"]
    F6 --> F6d["F6.4 Local self-check & privacy diagnostics<br/>(WAV self-check export / redacted report)"]
    F6 --> F6e["F6.5 App language & accessibility<br/>(system/ZH/EN/ES/TH · unified 1.5px icons · haptics)"]
```

### 2.1 Function Node to Interaction Mapping (Aligned with `origin/main` `fe5f288` + R1–R3) <a name="21-&#x529F;&#x80FD;&#x8282;&#x70B9;&#x5230;&#x4EA4;&#x4E92;&#x843D;&#x70B9;&#x8BE6;&#x8868;&#x5BF9;&#x9F50;-originmain-fe5f288--r1r3"></a>

| ID | Module | Capability gate | Tier | Primary attention role | Current status |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **F1.1** | SoC admission routing | Probe at startup (`soc_registry.toml` single source generates Kotlin/Dart tables) | L1 fullscreen guide | Prevent unsupported chipsets from wasting downloads | **Shipped** |
| **F1.2** | Model acquisition & import | Online mirrors / single-file SAF / ZIP64 (`>4 GiB .bbpack`, skipping trash/hidden SAF docs) | L1 / L3 page | Single-flight install pipeline (`ModelStoreController`) | **Shipped** |
| **F1.3** | 3-stage install progress | Online download or local SAF import | L1 / L3 footer | Eliminate fake-freeze anxiety at 100% (download/import → extract & verify → load) | **Shipped** (#108 / #165 / #168) |
| **F1.4** | Cold-start calibration wakeup | Model already on device | L1 main stage | `TerminalBootWorkspace` + `BraunLinearScale` (280ms anti-flicker, `UiAppearance`/`sourceKey` direct modality—no cold-start flash of TTS reading window) | **Shipped** (Wave 1 / #236) |
| **F2.1** | Reading window & cursor | `modality == tts` | L1 stage center | Undisputed lead actor (60%+ visual weight) | **Shipped** |
| **F2.2** | Preview text sheet | `modality == tts` | L2 sheet | v4 cardless 0.8px hairline input & sample list + 1.5px geometric checkmark | **Shipped** (Wave A) |
| **F2.3** | Voice switch & in-process hot-swap | `modality == tts` | L1 header + deck + L2 sheet | Cross-sample-rate in-process hot reload (keeps restart fallback where needed); single read-only voice (`!hasVoiceListAction`) turns bottom-right into "Model/Voice Info" sheet; v4 hairline rows + left active bar | **Shipped** (#110 / Wave A) |
| **F3.\*** | Voice Studio | `canCreateRole` (`roleCatalogAvailable && (voiceCloning \|\| styleControl)`) | L1 header `+` → subpage | Shown only for capable models; zero clutter | **Shipped** (enabled on VoxCPM2, auto-hidden on Ming) |
| **F4.\*** | System TTS & keep-alive | `systemTtsEligible` | L1 pill + L2 settings group | Fully hidden under music models; v4 cardless hairline settings page | **Shipped** (#110 / #121) |
| **F5.\*** | Infinity FM endless radio | `modality == music` (requires installing a compatible music pack via remote catalog or local import, e.g., ACE Flash `.bbpack`; built-in APK `app/assets/models.json` still marks `music_gen` as `coming_soon`) | L1 stage + L2 studio/library/poster sheets | Zero-prompt 1-tap play; skeuomorphic studio (`256f/10.24s` probe, bracket-free stationery lyrics, editable 7 official + custom FM stations, `Songs \| Lyrics` dual-tab library); process-scoped `MusicSessionHost` resume, 5-track LRU `MusicSessionCache`, `34ms` punched dot-matrix scrub wave, FM scale & symmetric 5 keys; `ALBUM_BREATHING_GAP` / `ROLLING_SHORT_SPLICE` dual transitions, `02:14 ∞` continuous timecode & tappable `Up Next` warm-up strip; QR-free portable-radio optical share poster | **Shipped** (#145–#177 + Waves 1–5) |
| **F6.1** | Model store & 1C eyebrow | All modalities | L1 header eyebrow + L3 page | Layout 1C 1-tap model switch; installed/available strictly mutually exclusive; 2-row anti-overflow; lightweight bottom import link | **Shipped** (#114 / #115 / #121 / #161) |
| **F6.2** | NPU/CPU badge | All modalities | L1 eyebrow suffix | Single bolt `⚡` (NPU) / chip icon (CPU); never fake when `null` | **Shipped** (#106 / #115) |
| **F6.3** | Dual-modality benchmark | `ModelCapabilities.benchmarkKind` (`none` / `ttsRtf` / `musicRtf`) describes active model's benchmark capability & modality (the entry itself in Settings/Model Store is not hidden by this field) | L2 settings / L3 model row → `BenchmarkPage` | Big measured RTF / TTFA readout (completed runs show inline `RTF x.xxx ›`), supporting TTS RTF and Music RTF | **Shipped** (#106 / #146 / #161) |
| **F6.4–6.5** | Local self-check / i18n / icons | All modalities (self-check WAV export targets TTS `PublicSelfCheck.run` pipeline) | L2 settings → `DiagnosticsPage` | 100% local, zero privacy leaks; unified 24u / 1.5px geometric icon family | **Shipped** (#121 / Wave A) |

> [!NOTE]
> **Removal boundary for `Prosody`**: `PR #185` (`ef560eb`) removed the dead Flutter `prosody_models.dart` and Android `ProsodyChannelHandler.kt` paths; `PR #244` (`35af394`) further removed the unused `voice-prosody` director crate, related `voice-service` prosody modules, and `ProsodyModelManager.kt` (`-6.8k LOC`). For compatibility, the frozen C-ABI `bellbird_stream_enable_audiobook`, text prosody punctuation handling in `crates/voice-models/src/text_frontend/prosody.rs`, existing type comments in `crates/voice-contract/`, legacy `prosody/*` handling in `BbpackInstaller`, and backup exclusion rules for `prosody_models/` remain intact. The Flutter UI layer (`app/lib/`) has zero `prosody` remnants, enforced jointly by `app/test/architecture_boundaries_test.dart` (Layer 4) and CI gates.

---

## 3. Director's Scene-by-Scene Script: Scheduling User Attention <a name="3-&#x5BFC;&#x6F14;&#x5206;&#x5E55;&#x5267;&#x672C;&#x7528;&#x6237;&#x8FDB;&#x5165;&#x8F6F;&#x4EF6;&#x7684;&#x6CE8;&#x610F;&#x529B;&#x8C03;&#x5EA6;"></a>

### Act I: First Launch (No Model on Device) <a name="&#x7B2C;&#x4E00;&#x5E55;&#x9996;&#x6B21;&#x8FDB;&#x5165;&#x673A;&#x5185;&#x65E0;&#x6A21;&#x578B;"></a>
- **Shot goal**: Within 3 seconds, answer "Can my phone run it → Which model do I pick → Where do I download/import it?"
- **Attention rules**:
  - **Zero empty shell playback controls**, **zero dead header bar**; the entire screen is dedicated to `ModelSelectionPage`.
  - Stable 2-row anti-overflow layout: Row 1 gives the model name full width (up to 2 wrapped lines) + lightweight trailing action; Row 2 shows size and de-duplicated subtitle (modality is already shown by the left broadcast/music icon—never repeat "Text-to-Speech").
  - Supports online fetching plus local single-file SAF / ZIP64 (`>4 GiB .bbpack`) import; on unsupported or pending-adaptation chipsets, online download CTAs are disabled and replaced by a clear explanation + copyable redacted hardware brief.

### Act II: Download & Install (Single-Flight Online & Local Import Pipeline) <a name="&#x7B2C;&#x4E8C;&#x5E55;&#x4E0B;&#x8F7D;&#x4E0E;&#x5B89;&#x88C5;&#x5728;&#x7EBF;&#x83B7;&#x53D6;--&#x672C;&#x5730;&#x5BFC;&#x5165;&#x5355;&#x98DE;&#x7BA1;&#x7EBF;"></a>
- **Psychological insight**: Users tolerate slowness, but never tolerate **being stuck at 100%**—to the human brain, that means "the app crashed."
- **Attention rules (3-stage transparency)**:
  - Online downloads and local SAF imports converge onto one 3-stage status bar: `① Download/Read Model Pack` → `② Extract & Verify` → `③ Load Engine`.
  - **Stage 1**: Online downloads show live percentage + transferred/total bytes + transfer rate (`MB/s` / `KB/s` / `B/s`); local SAF imports show stage and bytes read (no network speed shown, `bytesPerSecond = 0`). Both support "Cancel" at any time.
  - **Stage 2**: Online whole-pack verification (`verifying`) uses an indeterminate hairline progress bar (local import verification shows percentage when progress callbacks exist); entering `extracting` switches to real extracted byte percentage, still cancelable.
  - **Stage 3 (`initializing`)**: After atomic placement on disk, switches to an indeterminate NPU-load bar and disables Cancel to avoid half-initialized states.
  - Returning from background auto-reattaches active download/import progress while keeping `ModelSelectionPage` context intact.

### Act III: Daily Cold Start & Hot Switch (Braun RT 20 Calibration Scale Stage) <a name="&#x7B2C;&#x4E09;&#x5E55;&#x65E5;&#x5E38;&#x51B7;&#x542F;&#x52A8;&#x4E0E;&#x70ED;&#x5207;&#x6362;braun-rt-20-&#x6821;&#x51C6;&#x523B;&#x5EA6;&#x8868;&#x821E;&#x53F0;"></a>
- **Attention rules (smooth transition, direct modality entry, zero flicker illusion)**:
  - **0–280ms** (warm resume or instant return): `TerminalBootWorkspace` stays suppressed by the 280ms anti-flicker gate (`showLoadingHint == false`), keeping a quiet backdrop with no superfluous text.
  - **>280ms** (cold start, or home status refresh after hot-swap taking >280ms):
    - Uses persisted atomic `UiAppearance` (`modality` / `sourceKey` / palette) to enter the matching modality's calibration stage directly, **eliminating the jarring flash of the TTS reading window before jumping to music**.
    - Centers a **Braun RT 20 linear calibration scale (`BraunLinearScale`)** with symmetric modality icon, reporting real init stages (scan pack → verify cache → load NPU). **No play button is rendered during calibration** (`showControls == false`).
    - The header eyebrow displays a soft `Calibrating` pill (`engineCalibrationBadge`), morphing cleanly in place to a single bolt `⚡` or CPU chip icon once ready, with a bottom `Switch model ›` escape hatch.

### Act IV: Voice Main Stage (TTS Ready — VoxCPM2 / Ming 3.0) <a name="&#x7B2C;&#x56DB;&#x5E55;&#x8BED;&#x97F3;&#x4E3B;&#x821E;&#x53F0;tts-&#x5C31;&#x7EEA;&#x6001;--voxcpm2--ming-30"></a>
- **Header Layout 1C refinement (quiet base eyebrow + lead-actor title)**:
  - **Top-left 2-row hierarchy**: Upper eyebrow (tap to jump straight to `ModelSelectionPage` for in-process hot-reload switching with restart fallback) shows `[broadcast/🎵 modality icon] + privacy-safe short name + single bolt ⚡ / chip icon + ›`; lower large title showcases the active voice/role (`▾` when `hasVoiceListAction`).
  - **Top-right actions kept ruthlessly pure**: Only `+` (`canCreateRole`) and the **always-present `⚙` Settings icon**, maximizing horizontal breathing room for long model names and localized titles.
- **Bottom control deck**:
  - Center strictly keeps a **borderless bare 48px primary play button** (never wrap in extra rings or borders), paired with `HapticFeedback.mediumImpact()`.
  - Left/right voice-switch buttons are strictly gated by `supportsVoiceSwitching` (`!isMusic && voices.length > 1`): multi-voice shows `[Edit Text]` `[Prev Voice]` `[▶ Play]` `[Next Voice]` `[Voice/Role List]`; single-voice hides prev/next to maintain symmetry.
  - Bottom-right slot is gated by `hasVoiceListAction` (`supportsVoiceSwitching || canCreateRole`): even with 1 voice, if `canCreateRole == true`, bottom-right still opens the role list so users can create roles; only when there is a single read-only voice with no cloning/creation (`!hasVoiceListAction`) does it switch to the "Model/Voice Info" sheet (with a 1-tap jump to "Switch model"), never masquerading as a settings gear.
- **Unified secondary sheets (v4 cardless hairlines + 1.5px unified icons)**:
  - `ReadingSettingsSheet`, `ExcerptEditorSheet`, and `VoiceListSheet` share `0.8px` hairline dividers, zero chunky rounded cards, `>= 44dp` touch targets (rows `>= 48dp` / `56dp`), and 24u / 1.5px Braun geometric stroke icons.
  - Selected voice rows use a left `2.5px × 20px` rounded active bar + subtle `accent` tint + `accent` title color; selected preview passages use the same visual grammar plus a 1.5px geometric checkmark, cleanly distinguishing "currently active" from "tap to switch/preview."

### Act V: Infinity FM Music Main Stage (ACE Flash · Waves 1–5 Shipped) <a name="&#x7B2C;&#x4E94;&#x5E55;infinity-fm-&#x97F3;&#x4E50;&#x4E3B;&#x821E;&#x53F0;ace-flash--wave-15-&#x5DF2;&#x843D;&#x5730;"></a>
- **Core metaphor**: The same Braun offline terminal morphs from a "reader" into a **"pocket endless radio + local Walkman + portable optical-share radio"**—zero-prompt instant playback so users never stare at a blank prompt box.
- **4-slot layout & locked aesthetic red lines**:
  1. **Header Slot**: Upper row `🎵 ACE Flash ⚡ ›` (1-tap jump back to reading models); lower large title shows the current station name (e.g., `Late-Night Tipsy · Lo-Fi ▾`, tapping opens the editable 7 official + custom FM station catalog). Auto-hides `+` role creation.
  2. **Canvas Slot (`InfinityFmCanvas`)**:
     - **`34ms` low-power Braun dot-matrix waveform (`BraunDotMatrixWave`)**, supporting direct drag scrubbing (throttled to `<= 30 fps`).
     - **FM dial scale + monospace timecode**: Rolling continuous sessions show cumulative timecode (e.g., `02:14 ∞`); the favorite heart **`♡`** moves next to the timecode, freeing the bottom 5-button deck for symmetry.
     - **Tappable `Up Next` warm-up strip**: Displays live pre-buffer state and `LM Arrange → DiT Render → Decode` stage feedback.
     - **Locked aesthetic red lines**: No redundant `[Instrumental | Vocal]` toggle on the main screen, and no meaningless decorative dots.
  3. **Bottom Control Deck (`InfinityFmControls`)**:
     - Center strictly keeps the **borderless bare 48px `▶ / ⏸` primary play button**.
     - **Symmetric 5-button semantics**: `[Tune / Skeuomorphic Studio]` `[⏮ Replay Previous]` `[▶ / ⏸ Endless Stream]` `[⏭ Next Segment / Skip]` `[Radio & Library]` (`♡` favorite lives beside the timecode).
  4. **Skeuomorphic Studio & Archival Dual-Tab Library (Wave 2)**:
     - **Unified FM station model (`FmStation`)**: Editable 7 official stations + `[+]` custom FM stations (`language: 'auto'` auto-detects Chinese/English lyrics).
     - **`256f / 10.24s` single-window probe**: Measures true per-tier on-device speed inside the studio without short-window distortion.
     - **Bracket-free stationery lyrics (`LyricStationerySheet`)** + **`Songs | Lyrics` dual-tab library (`RadioLibrarySheet`)**, maintaining `1 lyric sheet → N generated tracks` provenance.
  5. **Session Resume, Dual Transitions & Dual Vocoder Backends (Waves 3–4)**:
     - **Process-scoped `MusicSessionHost` + 5-track LRU `MusicSessionCache`**: Seamlessly resumes playback across page exits or foreground switches, supporting replay of the last 5 tracks.
     - **Strictly separated dual transitions**: Track changes / non-Rolling switches use `ALBUM_BREATHING_GAP` (1.2s fade-out + 0.6s breathing silence + 0.15s soft fade-in); intra-Rolling-session joins use `ROLLING_SHORT_SPLICE` (0.2s short phase splice) while continuing to count `02:14 ∞`; **manual skips use a 0.25s short crossfade (`MANUAL_SKIP_FADE_FRAMES`)**.
     - **NPU‖GPU overlap & dual vocoder backends**: Releases the NPU permit early via `npuReleased` to trigger pre-generation of the next segment; the vocoder supports both the V79 **All-NPU FP16 vocoder** (`dec_pre`/`dec_front`/`dec_tail` with streaming stereo iSTFT, `#235`/`#240`) and the **Vulkan 256f vocoder** (`libvk_ace_decoder.so`, `#234`).
     - **Lock-screen Walkman & thermal backoff**: Android `MediaSession` foreground service (`MusicPlaybackService`) handles lock-screen/Bluetooth headset controls; high-heat throttling is managed centrally by `StereoMusicPlayer` / `MusicThermalPolicy` combining OS and battery temperature signals.
  6. **Braun Portable Pocket Radio Physical Share Poster (Wave 5, `#254`)**:
     - **QR-free optical score**: Encodes station frequency/style/lyrics/seed into the radio's perforated speaker grille dot matrix (`BraunPunchCodec`), exporting a physical poster PNG; inside the app, zero-permission system image picking performs **offline optical decode & restore** (no global `ACTION_SEND image/*` filter, zero added sensitive permissions).

### Act VI: Benchmarking & Troubleshooting (Trust Loop) <a name="&#x7B2C;&#x516D;&#x5E55;&#x8DD1;&#x5206;&#x4E0E;&#x6392;&#x969C;&#x4FE1;&#x4EFB;&#x95ED;&#x73AF;"></a>
- **Run a Benchmark (`BenchmarkPage`)**: `ModelCapabilities.benchmarkKind` (`none` / `ttsRtf` / `musicRtf`) describes the active model's benchmark capability and modality (the entry itself in Settings/Model Store is not hidden by `benchmarkKind`); both TTS (`BenchmarkKind.ttsRtf`, `PublicSelfCheck.run`) and Music (`BenchmarkKind.musicRtf`, `PublicSelfCheck.runMusic`) run real self-checks reporting RTF / TTFA and true backend (`NPU`/`CPU`); the channel layer (`DiagnosticsChannelHandler.runModelBenchmark`) returns unified status codes `OK`, `BUSY`, `CANCELLED`, `ENGINE_NOT_READY`, or `FAILED`.
- **Local Diagnostics Self-Check (`DiagnosticsPage`)**: Targets the TTS self-check pipeline (`PublicSelfCheck.run`) with WAV export and redacted reporting—100% local, zero privacy fields, never exposing private `.qtts` or absolute WAV paths.

---

## 4. Capability-Driven UI Contract (`ModelCapabilities`) <a name="4-&#x80FD;&#x529B;&#x9A71;&#x52A8;-ui-&#x5951;&#x7EA6;modelcapabilities"></a>

To uphold the hourglass architecture (never hardcode model IDs in Flutter, never touch frozen `crates/voice-contract/` C-ABI), capability info flows strictly one way along `Rust Pipeline Trait -> Kotlin EngineBridge.getEngineStatus() -> Flutter EngineStatus / ModelCapabilities`:

```dart
enum ModelModality { tts, music }

enum BenchmarkKind { none, ttsRtf, musicRtf }

/// Read-only UI contract jointly determined by active model runtime capabilities and loaded voices.
class ModelCapabilities {
  const ModelCapabilities({
    this.modality = ModelModality.tts,
    this.supportsVoiceSwitching = false,
    this.supportsVoiceCloning = false,
    this.supportsStyleControl = false,
    this.roleCatalogAvailable = false,
    this.systemTtsEligible = true,
    this.benchmarkKind = BenchmarkKind.ttsRtf,
  });

  final ModelModality modality;
  final bool supportsVoiceSwitching; // !isMusic && voiceCount > 1
  final bool supportsVoiceCloning;   // !isMusic && status.supportsVoiceCloning
  final bool supportsStyleControl;   // !isMusic && status.supportsStyleControl
  final bool roleCatalogAvailable;   // !isMusic && role catalog available
  final bool systemTtsEligible;      // modality == tts
  final BenchmarkKind benchmarkKind; // !ready ? none : (isMusic ? musicRtf : ttsRtf)

  bool get canCreateRole =>
      roleCatalogAvailable && (supportsVoiceCloning || supportsStyleControl);
  bool get hasVoiceListAction => supportsVoiceSwitching || canCreateRole;
}
```

### Single-Source-of-Truth Visibility Matrix <a name="&#x7EC4;&#x4EF6;&#x663E;&#x9690;&#x5355;&#x4E00;&#x771F;&#x6E90;&#x77E9;&#x9635;"></a>

| UI Widget / Slot | Decision source (`ModelCapabilities`) | Forbidden anti-pattern |
| :--- | :--- | :--- |
| Header `⚙` Settings button | **Always visible** (pinned top-right) | Moving to bottom-right on single-voice models |
| Header `+` New Role | `canCreateRole` | Checking `modelName.contains('voxcpm')` |
| Header title dropdown `▾` | `hasVoiceListAction \|\| modality == music` | Showing an arrow when non-interactive |
| Model eyebrow accel icon | Shows single bolt `⚡` / chip icon per `htpActive` (hidden when `null`) | Coercing unknown `null` to `CPU`, or duplicating text in top-right |
| Model list row layout | Row 1 gives model name full width (up to 2 lines) + trailing light action; Row 2 shows size & de-duplicated subtitle, with completed benchmarks as clickable `RTF x.xxx ›` | Cramming long model name, size, and multi-segment benchmark text onto one line |
| Center main canvas | `modality` (`tts -> ReadingWindow`, `music -> InfinityFmCanvas`) | Stacking two canvases on one page; putting `[Instrumental\|Vocal]` or meaningless dots on the music stage |
| Center primary play button | **Borderless bare 48px** icon button (all modalities) | Wrapping the play button in extra rings or borders |
| System TTS guide & keep-alive group | `systemTtsEligible` | Prompting to bind system TTS while on a music model |
| Deck prev/next voice keys | `modality == tts && supportsVoiceSwitching` | Showing dead grey buttons on single-voice models |
| Deck bottom-right slot | TTS multi-voice/creatable roles → Role list; TTS single read-only voice → Model/Voice info; Music → Radio & Library | Button vanishing unexplained or morphing into Settings |

---

## 5. Six Iron Laws of Bellbird UI/UX (Design Doctrine) <a name="5-bellbird-uiux-&#x516D;&#x6761;&#x94C1;&#x5F8B;design-doctrine"></a>

1. **State Visibility Law**: Any local I/O, verification, extraction, NPU load, or inference prep exceeding 300ms must display an explicit stage name and progress feedback—never a silent spinner or stuck at 100%.
2. **One Screen, One Lead Actor Law**: Following Braun subtractive aesthetics and v4 cardless hairlines, every screen keeps a single visual focal point without heavy cards or extra popups for rare options; all modalities share the borderless bare 48px primary play button.
3. **Capability-Driven Law**: Every widget's visibility, copy, and deck semantics must flow from `ModelCapabilities`—zero hardcoded model names, zero ghost toggles with no UI effect.
4. **Stable Navigation Anchor Law**: High-frequency global anchors (like top-right `⚙` Settings) stay fixed in space and never teleport across model capabilities.
5. **Hardware Truth Law**: NPU/CPU badges, RTF, and extracted byte counts must come from genuine lower-layer callbacks; when unavailable, leave blank or mark "Unknown"—never fabricate.
6. **Zero Information Redundancy Law**: Each model or feature entity appears only once per view—"Installed" and "Available" are strictly mutually exclusive without duplicating owned options or secondary tech badges; deleting a local model returns it to "Available."

---

## 6. Shipped Milestones & "Architecture = Function" Evolution Blueprint <a name="6-&#x5DF2;&#x843D;&#x5730;&#x91CC;&#x7A0B;&#x7891;&#x4E0E;&#x67B6;&#x6784;&#x5373;&#x529F;&#x80FD;&#x6F14;&#x8FDB;&#x84DD;&#x56FE;"></a>

### 6.1 Shipped Milestones (`origin/main` `fe5f288` + Flutter R1–R3) <a name="61-&#x5DF2;&#x843D;&#x5730;&#x91CC;&#x7A0B;&#x7891;originmain-fe5f288--flutter-r1r3"></a>

| Milestone | Key PRs / commits | Core deliverables |
| :--- | :--- | :--- |
| **UX foundation & capability contract** | `#106` / `#108` / `#109` / `#110` | Ming `PipelineDiagnostics` fix, 3-stage download progress, anti-flicker cold-start feedback, `ModelCapabilities` 4-slot layout & single-voice info sheet |
| **De-duplication & 1C header refinement** | `#114` / `#115` / `#121` | Mutually exclusive model lists + broadcast/music icons, layout 1C direct eyebrow switch + 2-row anti-overflow, v4 cardless hairline settings + unified 1.5px icon family + borderless bare 48px haptics |
| **Full-stack Infinity FM endless music** | `#145`–`#148` / `#152`–`#155` / `#164` / `#170` / `#172` / `#177` / `#234` / `#235` / `#240` | 16 KB-aligned in-process Vulkan / V79 All-NPU FP16 dual vocoders, `bellbird_music_*` C-ABI/JNI (zero edits to frozen ABI), 48 kHz stereo, NPU‖GPU overlap stream, Rolling Latent continuation, lock-screen `MediaSession` & thermal backoff |
| **Single-flight install, layering & ghost removal** | `#150` / `#156` / `#161` / `#165` / `#168` / `#176` / `#178` / `#179` / `#244` | `soc_registry.toml` generating Kotlin/Dart tables, single-file SAF & ZIP64, hoisted `ModelStoreController`, Android 7-subpackage cleanup, physical removal of `voice-prosody` (`-6.8k LOC`) |
| **Wave A presentation polish** | `#182` | `ExcerptEditorSheet` and `VoiceListSheet` unified onto v4 cardless `0.8px` hairlines + 1.5px geometric icons + left active bar |
| **Music experience Waves 1–5** | `#236` / `#242` / `#247` / `#248` / `#254` | RT 20 linear calibration scale cold start, skeuomorphic studio & stationery lyrics, `MusicSessionHost` 5-track LRU + `34ms` dot-matrix scrub wave, dual transitions & `02:14 ∞` timecode, Braun portable-radio QR-free optical share poster |
| **Flutter refactor R1–R3** | `76f151a` / `2627e75` | Extracted modality flow Coordinators to slim the home shell, split `infinity_fm/` into 4 subpackages, extracted `MusicStudioController` & `MusicBenchmarkTracker`, cleared all 11 `core -> features` inversions and all Feature circular deps (strict DAG), landed `app/test/architecture_boundaries_test.dart` guard |
| **Waves 6A–6C unified design system & 8-color OKLCH** | `#268` / `#271` / Wave 6C-1 / Wave 6C-2 | Converged 10-element Braun design system (`BraunTerminalStage` / `BraunFullPage` / `BraunSheetScaffold` / `BraunScriptStage` / `BraunAcousticGrille` / `BraunCrystalProgressBar` / `BraunLinearScale` / `BraunSignalTriad` / `BraunPrimaryButton` / `BraunEtched*`); zero background animations; dark/light dual-shell adaptation across all sheets & subpages; merged single 8-color OKLCH table `MorandiPalette.allPalettes` (back-compat for posters `0..4`, index `3` upgraded to classic light aluminum `oatKhaki`, `6` to `celadonPorcelain`, `5/7` to caramel terracotta / indigo ink); a distinct palette for each of the seven official stations (`1/4/3/6/0/2/5`); Dart & Kotlin posters derive `MAX_PALETTE_INDEX = 7` from the OKLCH single source while enforcing optical lightness invariants |

### 6.2 Shipped "Architecture = Function" Strict-DAG Flutter Tree (`app/lib/`) <a name="62-&#x5DF2;&#x843D;&#x5730;&#x7684;&#x67B6;&#x6784;&#x5373;&#x529F;&#x80FD;flutter-&#x4E25;&#x683C;-dag-&#x76EE;&#x5F55;&#x7ED3;&#x6784;applib"></a>

Following Android's 7-subpackage cleanup (`#179`) and Flutter **R1–R3** layering, `app/lib/` mirrors the product function tree directly and is enforced automatically on every `flutter test` via `app/test/architecture_boundaries_test.dart`:

```text
app/lib/
├── main.dart                     # Thin entrypoint (startup & theme assembly)
├── core/                         # Cross-modal neutral base (strictly forbids importing shell/ or features/)
│   ├── capabilities/             # ModelCapabilities + TerminalWorkspace 4-slot interface
│   ├── platform/                 # Domain-split bridges (engine / model_store / tts / music / diagnostics)
│   │   └── models/               # Pure platform transfer DTOs (diagnostic_snapshot / model_benchmark / model_guide_info / soc_arches_gen / reading_setup / music_playback_state / music_platform_models)
│   ├── design/                   # 10-element Braun/OKLCH visual primitives (braun_crystal_progress_bar / braun_linear_scale / braun_primitives / braun_script_stage / braun_signal_triad / braun_play_button / morandi_palettes / sheet_container / player_symbol / voice_ribbon)
│   └── l10n/                     # Localization strings (en / zh / es / th)
├── shell/                        # Thin Braun 4-slot shell (forbids importing secondary sheets/codecs directly)
│   ├── braun_voice_home.dart     # Home shell (orchestrates sheets via Coordinators, injects benchmark nav via onOpenBenchmark)
│   ├── voice_header.dart         # Layout 1C dual-row header
│   ├── reading_settings_sheet.dart # Settings sheet (gated by systemTtsEligible)
│   └── terminal_boot_workspace.dart # Modality-neutral RT 20 boot calibration stage (Wave 1, #236)
└── features/                     # Strict acyclic DAG mirroring the function tree 1:1 (0 circular deps)
    ├── models/                   # F1 + F6.1 model discovery, 3-stage download/import & local store (zero dep on diagnostics/)
    ├── tts_reading/              # F2 reading window, cursor, preview sheet, voice list, TtsReadingCoordinator, HomePlaybackController
    ├── voice_studio/             # F3 Voice Studio (RoleEditor / Trim / InlineRecorder / RoleApi, zero dep on tts_reading/)
    ├── infinity_fm/              # F5 endless radio (split into 4 crisp subpackages)
    │   ├── player/               # Main canvas, 34ms dot-matrix scrub wave, symmetric 5 keys, Coordinator, playback/resume/prebuffer/Rolling FSM
    │   ├── studio/               # Skeuomorphic studio, tactile controls, FM station store, bracket-free stationery lyrics, 256f probe & MusicStudioController
    │   ├── library/              # Songs|Lyrics dual-tab library sheet & controller
    │   └── poster/               # Braun portable-radio poster renderer, punch codec & offline optical import sheet
    └── diagnostics/              # F6.3–6.4 dual-modality benchmarks & privacy self-check
```

- **Automated architecture boundary guards** (`app/test/architecture_boundaries_test.dart`):
  1. **Layer 1**: `core/` strictly forbids importing/exporting `shell/` or `features/`;
  2. **Layer 2**: DFS over `features/` cross-domain deps finds **0 circular dependencies**, explicitly banning `models -> diagnostics` and `voice_studio -> tts_reading`;
  3. **Layer 3**: `shell/braun_voice_home.dart` strictly forbids directly importing secondary sheets or codec implementations;
  4. **Layer 4**: Zero `prosody` ghost remnants across all files in `app/lib/`;
  5. **Pure-Dart seams**: `music_playback_state.dart`, `music_radio_policy.dart`, and `music_continuation_state.dart` have zero imports of `package:flutter`, `dart:ui`, or `music_radio_models`.
- **Future note**: `HomePlaybackController` currently stays in `features/tts_reading/` handling engine cold start, language preference, and crash recovery; when a 3rd modality (e.g., real-time dialogue/ASR) arrives, extract a neutral `core/engine/engine_session_controller.dart`.

> Note: Design-review Morandi mockups live in a local review workspace (no large binary images committed to the repo); the prose and capability contracts above are the single source of truth for all official visual specifications.
