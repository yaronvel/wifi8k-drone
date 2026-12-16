#!/usr/bin/env bash
# (Re)open the keyboard flight window: closes a running one first (by PID), then starts it.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
for p in $(pgrep -f "python3 scripts/keyboard_fly.py"); do kill "$p" 2>/dev/null; done
sleep 0.5
cd "$REPO_DIR" && GZ_IP=127.0.0.1 exec python3 scripts/keyboard_fly.py --snapshot logs/kbd_window.png "$@"
