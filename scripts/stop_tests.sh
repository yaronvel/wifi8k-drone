#!/usr/bin/env bash
# stop_tests.sh: stop a run_tests.sh batch: the batch loops, the windows, and the sims of slots 0-3.
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
for p in $(pgrep -f "scripts/run_tests.sh") $(pgrep -f "scripts/run_test.sh"); do kill "$p" 2>/dev/null; done
for p in $(pgrep -f "python3 scripts/keyboard_fly.py"); do kill "$p" 2>/dev/null; done
for n in 0 1 2 3; do bash "$REPO_DIR/scripts/stop.sh" "$n" >/dev/null 2>&1; done
sleep 1
echo "left: $(pgrep -fc 'gz sim|bin/px4 ' || true)"
