#!/usr/bin/env bash
# stop_window.sh: close the keyboard window(s) (a recording then encodes what it has) and land.
for p in $(pgrep -f "python3 scripts/keyboard_fly.py"); do kill "$p" 2>/dev/null; done
"${PX4_DIR:-$HOME/PX4-Autopilot}/build/px4_sitl_default/bin/px4-commander" --instance 0 mode auto:land >/dev/null 2>&1
echo stopped
