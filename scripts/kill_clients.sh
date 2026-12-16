#!/usr/bin/env bash
# Close the keyboard window / autopilot / tests (by PID; the sim keeps running).
for name in keyboard_fly.py autopilot.py fly_test.py; do
  for p in $(pgrep -f "scripts/$name"); do kill "$p" 2>/dev/null && echo "closed $name ($p)"; done
done
true
