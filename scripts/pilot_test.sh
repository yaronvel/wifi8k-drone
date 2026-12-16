#!/usr/bin/env bash
# pilot_test.sh WORLD X,Y,Z [seconds]: visible window, drone teleported to X,Y,Z (facing +x),
# autopilot on, its decisions logged every 0.5 s to /root/cave-logs/pilot.log.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
for p in $(pgrep -f "python3 scripts/keyboard_fly.py"); do kill "$p" 2>/dev/null; done
sleep 0.5
cd "$REPO_DIR"
GZ_IP=127.0.0.1 timeout "${3:-150}" python3 scripts/keyboard_fly.py --world "$1" --spawn "$2" \
  --snapshot logs/kbd_window.png --reset --take-control --pilot-log > /root/cave-logs/pilot.log 2>&1
echo "done" >> /root/cave-logs/pilot.log
