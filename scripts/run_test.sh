#!/usr/bin/env bash
# run_test.sh SLOT WORLD: one Rob1 test, start to finish.
#   own sim (PX4 instance SLOT, Gazebo partition caveSLOT) -> visible window (tiled by slot),
#   Rob1 takes control 3 s after start -> stops on landing at the end, on a crash, or after 4 min
#   -> logs/tests/NAME.json (result) + logs/tests/NAME.mp4 (the window, 10 fps) + .log
# Env: OUT_NAME (output names, default the world), ROB1 (pilot module, default rob1, e.g. rob1_v0),
#      TEST_TIMEOUT (s, default 240)
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
N="$1"; W="$2"
OUT="$REPO_DIR/logs/tests"; mkdir -p "$OUT" /root/cave-logs
NAME="${OUT_NAME:-$W}"
FR="/root/cave-logs/frames_$NAME"; rm -rf "$FR"
cd "$REPO_DIR"
INSTANCE="$N" bash scripts/launch_headless.sh "$W" > "$OUT/$NAME.launch.log" 2>&1 &
LPID=$!
for _ in $(seq 150); do grep -q "Ctrl+C to stop\|not ready\|did not start" "$OUT/$NAME.launch.log" && break; sleep 1; done
if ! grep -q "Ctrl+C to stop" "$OUT/$NAME.launch.log"; then
  echo "{\"world\": \"$W\", \"error\": \"sim did not start\"}" > "$OUT/$NAME.json"
  bash scripts/stop.sh "$N"; kill "$LPID" 2>/dev/null; exit 1
fi
GZ_PARTITION="cave$N" GZ_IP=127.0.0.1 ROB1="${ROB1:-rob1}" timeout "${TEST_TIMEOUT:-240}" \
  python3 scripts/keyboard_fly.py --world "$W" --instance "$N" \
  --take-control --record "$FR" --quit-after-land --quit-after-crash --result "$OUT/$NAME.json" \
  --win-scale 0.55 --win-pos "$((10 + N * 470)),40" --pilot-log > "$OUT/$NAME.log" 2>&1
bash scripts/stop.sh "$N" >/dev/null 2>&1; kill "$LPID" 2>/dev/null
ffmpeg -y -loglevel error -framerate 10 -i "$FR/f%05d.jpg" -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
  -c:v libx264 -pix_fmt yuv420p -crf 26 -movflags +faststart "$OUT/$NAME.mp4" && rm -rf "$FR"
echo "$NAME done: $(cat "$OUT/$NAME.json" 2>/dev/null | tr -d '\n ' | cut -c1-200)"
