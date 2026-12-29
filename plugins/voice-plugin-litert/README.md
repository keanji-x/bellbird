# Experimental LiteRT ABI v3 Plugin (`libvoice_plugin_litert.so`)

Standalone, zero-GMS Bellbird ABI v3 accelerator plugin targeting **LiteRT v2.5.0**
for non-Qualcomm devices (MediaTek Dimensity NPU, Google Pixel Tensor NPU, and
cross-vendor GPU via ML Drift / OpenCL / GLES).

> **Experimental (PR 1):** Scope covers reflection-driven stateless float32 `.tflite`
> subgraphs (`voxcpm2.locdit.b1`, `voxcpm2.locdit.b4`, `voxcpm2.locenc.b1`,
> `voxcpm2.locenc.b4`, or any generic stateless float32 subgraph declared in
> `accel_bundle_manifest.json`). Core `libvoice_engine.so` and `voice-contract`
> remain completely untouched.

## Fetch LiteRT v2.5.0 SDK (never commit vendor binaries)

```bash
scripts/fetch-litert-sdk.sh --out-dir /path/to/litert-sdk --with-host
```

## Build

Android `arm64-v8a` (16 KB `PT_LOAD` aligned, `-fvisibility=hidden`, `-static-libstdc++`, `-Werror`):

```bash
LITERT_ROOT=/path/to/litert-sdk \
ANDROID_NDK_HOME=/path/to/android-ndk \
  plugins/voice-plugin-litert/build.sh --target android
```

Linux `x86_64` host (for local ABI v3 verification and numeric SNR tests):

```bash
LITERT_ROOT=/path/to/litert-sdk \
  plugins/voice-plugin-litert/build.sh --target host
```

## Target Tags & Anti-Silent-CPU-Fallback Policy

| `target_tag` | Accelerator | Policy |
| :--- | :--- | :--- |
| `litert:npu` | `kLiteRtHwAcceleratorNpu` | Fails closed unless `LiteRtCompiledModelIsNonCpuFullyAccelerated()` returns `true` (reports `delegated/total nodes`). |
| `litert:gpu` | `kLiteRtHwAcceleratorGpu` | Fails closed unless `LiteRtCompiledModelIsNonCpuFullyAccelerated()` returns `true`. |
| `litert:cpu` | `kLiteRtHwAcceleratorCpu` | **Host-only** when `VOICE_LITERT_ALLOW_CPU=1`; unconditionally rejected on Android (`#ifdef __ANDROID__`). |

On MediaTek NPU targets, `use_get_supported_operations = false` is passed via the `"mediatek"`
opaque option to avoid a `NeuronCompilation_getSupportedOperations` NULL-dereference
SIGSEGV on Dimensity 9400 / Android 16.

When multiple vendor Dispatch or CompilerPlugin libraries (or subdirectories/directory symlinks)
coexist in `runtime_dir` (for example, both MediaTek and Google Tensor bundled in
`voxcpm2-core-litert`), `litert:npu` automatically isolates the active vendor into
`<app_cache_dir>/litert_vendor_dispatch/<ver_tag>_<vendor>_<rdir_hash16>` via exact symlinks
pointing to `realpath(runtime_dir)` and passes that directory for both
`kLiteRtEnvOptionTagDispatchLibraryDir` and `kLiteRtEnvOptionTagCompilerPluginLibraryDir` (while
keeping `kLiteRtEnvOptionTagRuntimeLibraryDir` set to `runtime_dir`). This prevents LiteRT 2.5.0
from recursively picking and locking onto the wrong vendor Dispatch singleton, and fails closed
if the vendor cannot be identified, `cache_dir` cannot be isolated outside `accel/`, or the staging
directory is symlinked or contains unexpected subdirectories.

## Unit Tests

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -Icrates/voice-hal/include \
  plugins/voice-plugin-litert/test_litert_plugin.cpp \
  -o /path/to/tmp/test_litert_plugin
/path/to/tmp/test_litert_plugin
```
