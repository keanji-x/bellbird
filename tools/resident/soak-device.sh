#!/system/bin/sh
# Run in a private test directory with ./voice-cli and a relative model path.
# Use only fixed CLI test paragraphs. No playback or system-setting changes.
set -eu
seconds=${1:-3600}
model=${2:-voxcpm2.qtts}
[ "$seconds" -gt 0 ] && [ "$seconds" -le 7200 ] || exit 2
[ -r "$model" ] && [ -x ./voice-cli ] || exit 2
uptime_sec() { read -r t rest < /proc/uptime; echo "${t%%.*}"; }
start=$(uptime_sec)
child=
cleanup() {
  if [ -n "$child" ]; then
    kill "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
while :; do
  elapsed=$(($(uptime_sec) - start))
  data=$(dumpsys battery)
  level=$(echo "$data" | awk '$1=="level:" {print $2; exit}')
  temp=$(echo "$data" | awk '$1=="temperature:" {print $2; exit}')
  charge=$(echo "$data" | awk '/Charge counter:/ {print $3; exit}')
  wake=$(dumpsys power | awk '/mWakefulness=[A-Za-z]/ && !found {print $1; found=1}')
  echo "elapsed=$elapsed level=$level temp_deci_c=$temp charge_uah=$charge $wake"
  if [ -z "$level" ] || [ -z "$temp" ] || [ "$level" -le 30 ] || [ "$temp" -ge 390 ]; then
    echo "Stopped at battery guard"
    exit 3
  fi
  if [ -n "$child" ] && ! kill -0 "$child" 2>/dev/null; then
    wait "$child" || exit 4
    exit 5
  fi
  if [ "$elapsed" -ge "$seconds" ]; then
    echo "Window complete elapsed=$elapsed"
    exit 0
  fi
  if [ -z "$child" ]; then
    ./voice-cli stream-sim --qtts "$model" --repack-dir ./cache --rate 1.25 --rounds 10000 --pace-ms 600 &
    child=$!
  fi
  delay=$((seconds - elapsed))
  if [ "$delay" -gt 60 ]; then delay=60; fi
  sleep "$delay"
done
