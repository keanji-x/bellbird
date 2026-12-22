#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ANDROID_SERIAL:?select a test device}" "${ANDROID_HOME:?SDK}" "${KOTLIN_LIB:?Gradle lib directory}"
model=${1:?absolute device path to qtts}
[[ $model =~ ^/[a-zA-Z0-9./_-]+$ ]]
sdk=$ANDROID_HOME/platforms/android-35/android.jar
adb=$ANDROID_HOME/platform-tools/adb
lib=$(echo "$KOTLIN_LIB"/kotlin-stdlib-[0-9]*.jar)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src=app/android/app/src/main
java -cp "$KOTLIN_LIB/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -no-reflect \
  -cp "$lib:$sdk" \
  "$src"/kotlin/io/bellbird/tts/{BellbirdTtsService,EngineBridge}.kt \
  "$src"/kotlin/io/bellbird/tts/speech/{PreviewPlayer,SpokenText,VoicePreferences}.kt \
  tools/resident/DeviceCancel.kt -d "$tmp/test.jar"
"$ANDROID_HOME/build-tools/${BUILD_TOOLS:-36.0.0}/d8" --min-api 31 --lib "$sdk" --output "$tmp/run.jar" "$tmp/test.jar" "$lib"
remote=$("$adb" shell mktemp -d /data/local/tmp/bellbird-cancel.XXXXXXXX | tr -d '\r')
[[ $remote =~ ^/data/local/tmp/bellbird-cancel\.[a-zA-Z0-9]+$ ]]
trap 'rm -rf "$tmp"; "$adb" shell rm -rf "$remote"' EXIT
"$adb" push "$tmp/run.jar" "$src/jniLibs/arm64-v8a/libvoice_jni.so" "${VOICE_SO:-$src/jniLibs/arm64-v8a/libvoice_engine.so}" "$remote/"
"$adb" shell "cd $remote && chmod 444 run.jar && mkdir cache && CLASSPATH=$remote/run.jar LD_LIBRARY_PATH=$remote app_process /system/bin io.bellbird.tts.DeviceCancelKt $model $remote/cache"
