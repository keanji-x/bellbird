#!/usr/bin/env bash
# Experimental single-window profile only. Usage in crates/model-ace/README.md.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/window_env.sh"
cd "$here/../../.."
b="$PWD/target/bird-flash"
n="$PWD/target/ace-flash/npu"
py="$n/venv/bin/python"
assets=${ACE_ASSETS:-$b/fixture}
refs=$assets/ref
ndk=${ANDROID_NDK_HOME:-/opt/android-ndk-r29}
bin=$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/new-cargo}"
export CARGO_HOME="${CARGO_HOME:-$PWD/target/cargohome}"
export CC_aarch64_linux_android="$bin/aarch64-linux-android31-clang"
export CXX_aarch64_linux_android="$bin/aarch64-linux-android31-clang++"
export AR_aarch64_linux_android="$bin/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
mkdir -p "$b"
tags=(ace.decoder lyrics0 lyrics1 words2 prompt{0..2} front flow{0..5} tail write inject head music{0..5})
case ${1:-} in
    prepare)
        model="${2:?Path to the Flash Q4_0 GGUF}"
        echo "f29daa96bcb624b4961ce24b92797cf33638bbb04cc28f921211d90a0b63a942  $model" | sha256sum -c -
        graphs=$assets/graphs
        noise=()
        if [[ -n ${ACE_NOISE:-} ]]; then noise=(--noise "$ACE_NOISE"); fi
        "$py" "$here/prepare_flash.py" "$model" "$assets" "${noise[@]}"
        "$py" "$here/extract.py" "$model" "$assets/decoder.npz"
        "$py" "$here/export_decoder.py" "$assets/decoder.npz" "$graphs/ace.decoder.onnx"
        "$py" "$here/lm_graphs.py" "$model" "$assets"
        for i in {0..5}; do
            "$py" "$here/tower.py" "$model" dit 279 "$((4*i))" "$((4*i+4))" "$graphs/flow$i.onnx"
            "$py" "$here/cache_graph.py" "$model" "music$i" "$graphs"
        done
        for i in 0 1 2; do
            name=lyrics$i
            if [[ $i == 2 ]]; then name=words2; fi
            "$py" "$here/tower.py" "$model" lyrics 27 "$((8*i))" "$((8*i+8))" "$graphs/$name.onnx"
            "$py" "$here/tower.py" "$model" prompt 122 "$((8*i))" "$((8*i+8))" "$graphs/prompt$i.onnx"
        done
        export LD_LIBRARY_PATH="$("$py" -c 'import onnxruntime_qnn as q; from pathlib import Path; print(Path(q.__file__).parent)'):${LD_LIBRARY_PATH:-}"
        for tag in "${tags[@]}"; do
            "$py" "$here/compile_v79.py" "$graphs/$tag.onnx" "$assets/$tag"
        done
        exit ;;
    build)
        export ORT_HEADERS_DIR="$n/android/headers" ORT_LIBS_DIR="$n/android/jni/arm64-v8a"
        bash plugins/voice-plugin-qnn/build.sh
        cargo run -p voice-cli -- verify-plugin target/plugins/arm64-v8a/libvoice_plugin_qnn.so
        cargo build --release --target aarch64-linux-android -p model-ace
        "$CXX_aarch64_linux_android" -std=c++17 -O2 -static-libstdc++ -Wl,-z,max-page-size=16384 "$here/pcm.cpp" -o "$b/pcm"
        exit ;;
    run) ;;
    *) echo 'Expected prepare, build or run' >&2; exit 2 ;;
esac
rt=${QNN_ANDROID_RUNTIME:?Supply Android V79 runtime}
[[ $(adb get-state) == device && $(adb shell getprop ro.soc.model) == SM8750* ]]
out=$(mktemp -d "$b/result.XXXXXXXX")
echo "Result directory: $out"
r=$(adb shell mktemp -d /data/local/tmp/birdflash.XXXXXXXX)
[[ $r =~ ^/data/local/tmp/birdflash\.[a-zA-Z0-9]{8}$ ]]
trap 'adb shell rm -rf "$r"' EXIT
adb push "$CARGO_TARGET_DIR/aarch64-linux-android/release/model-ace" \
    target/plugins/arm64-v8a/libvoice_plugin_qnn.so "$n/android/jni/arm64-v8a/libonnxruntime.so" \
    "$rt"/libQnn{Htp,System,HtpV79Skel,HtpV79Stub}.so "$refs"/{lm.prefix,lyrics.emb,prompt.emb,loop_initial,music_emb,dit_emb,condition} \
    "$b/pcm" "$r/"
for tag in "${tags[@]}"; do
    adb shell "cd $r && mkdir $tag"
    adb push "$assets/$tag"/{audit.json,accel_bundle_manifest.json,"$tag.ctx.onnx"} "$r/$tag/"
done
adb shell "cd $r && chmod 700 model-ace pcm"
execute() {
    date +%s.%N >"$out/$1.start"
    adb shell "cd $r && LD_LIBRARY_PATH=$r ADSP_LIBRARY_PATH='$r;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp' ./model-ace $1" | tee "$out/$1.log"
    date +%s.%N >"$out/$1.end"
}
execute song
adb shell "cd $r && ./pcm song.spectrum.f32 clip.wav"
date +%s.%N >"$out/pcm.end"
for file in clip.wav sample.ids lyrics.encoded prompt.encoded; do adb pull "$r/$file" "$out/"; done
"$py" "$here/../check.py" "$out/clip.wav"
if [[ -n ${ACE_BASELINE:-} ]]; then
    adb push "$ACE_BASELINE/sample.ids" "$r/reference.ids"
    execute replay
    adb shell "cd $r && for i in \$(seq 0 127); do cat scores\$i.f32 || exit; done > scores.bin && mv reference.ids sample.ids"
    adb pull "$r/scores.bin" "$out/"
    execute flow
    execute decode
    adb shell "cd $r && ./pcm song.spectrum.f32 replay.wav"
    adb pull "$r/replay.wav" "$out/"
    "$py" "$here/../compare.py" "$ACE_BASELINE/clip.wav" "$out/replay.wav" | tee "$out/replay-wave.txt"
fi
