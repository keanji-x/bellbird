#!/usr/bin/env bash
# Run only when the test phone is available. No changes to power or audio settings.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mode="${1:---full}"
case "$mode" in
  --quick) seconds=45 ;;
  --full) seconds=90 ;;
  *) echo "Usage: $0 [--quick|--full]" >&2; exit 64 ;;
esac
if (( $# > 1 )); then echo "Only one mode is allowed." >&2; exit 64; fi
# Example: ADB_CMD='adb -s SERIAL'. Arguments are passed without shell evaluation.
read -r -a bridge <<< "${ADB_CMD:-adb}"
device() { "${bridge[@]}" "$@"; }
if [[ "$(device get-state)" != device ]]; then
  echo "未检测到已授权的小米 15。请检查连接，多设备时请指定 ADB_CMD。" >&2
  exit 1
fi
echo "设备 $(device shell getprop ro.product.model)"
power="$(device shell dumpsys power)"
if ! grep -q 'mWakefulness=Awake' <<< "$power"; then
  echo "请先亮屏并保持唤醒。HyperOS Doze 可能把 Prime 核限到 1.01 GHz。" >&2
fi
remote=/data/local/tmp/bellbird-eval
cli=target/android-dist/arm64-v8a/voice-cli
if [[ ! -x "$cli" ]] || [[ -n "$(find crates -type f -newer "$cli" -print -quit)" ]]; then
  VOICE_BACKEND=kleidiai-backend bash scripts/build-android.sh
fi
device shell mkdir -p "$remote/repack"
device push "$cli" "$remote/voice-cli"
device shell chmod 755 "$remote/voice-cli"
for model in voxcpm_1.5.qtts; do
  src="target/models/$model"
  hash="$(sha256sum "$src" | cut -d' ' -f1)"
  prior="$(device shell "if test -f '$remote/$model'; then sha256sum '$remote/$model'; fi")"
  if [[ "${prior%% *}" != "$hash" ]]; then
    device push "$src" "$remote/$model.part"
    actual="$(device shell sha256sum "$remote/$model.part")"
    [[ "${actual%% *}" == "$hash" ]] || { echo "模型校验失败 $model" >&2; exit 1; }
    device shell mv "$remote/$model.part" "$remote/$model"
  fi
done
cd tools/eval-bench
exec uv run --locked python -m eval_bench.runner ablation --target adb "$mode" \
  --adb-cmd "${ADB_CMD:-adb}" --remote-dir "$remote" --live-seconds "${LIVE_SECONDS:-$seconds}"
