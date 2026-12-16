#!/usr/bin/env bash
# record_autopilot.sh [world] [out.mp4]: video of one autopilot run, start to finish.
# Opens the keyboard window (visible), resets the drone to the start, presses TAKE CONTROL,
# records the window at 10 fps until the drone has landed at the end, then encodes an H.264 MP4.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORLD="${1:-tunnel_box}"
OUT="${2:-$REPO_DIR/logs/autopilot_$(date +%Y%m%d-%H%M%S).mp4}"
FRAMES=/root/cave-logs/rec_frames
rm -rf "$FRAMES"; mkdir -p "$FRAMES"
for p in $(pgrep -f "python3 scripts/keyboard_fly.py"); do kill "$p" 2>/dev/null; done
sleep 0.5
cd "$REPO_DIR"
GZ_IP=127.0.0.1 timeout 900 python3 scripts/keyboard_fly.py --world "$WORLD" --snapshot logs/kbd_window.png \
  --reset --take-control --record "$FRAMES" --quit-after-land
n=$(ls "$FRAMES" | wc -l)
echo "frames: $n"
[ "$n" -gt 0 ] || { echo "no frames recorded"; exit 1; }
ffmpeg -y -loglevel error -framerate 10 -i "$FRAMES/f%05d.jpg" \
  -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart "$OUT"
echo "video: $OUT"
